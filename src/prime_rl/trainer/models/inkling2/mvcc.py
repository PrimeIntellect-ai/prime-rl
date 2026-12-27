"""Single-pass MVCC FlexAttention compiler for native PrimeRL Inkling 2.

Compiles a batch of multi-turn `MutationProgram` trajectories (each carrying
deterministic inter-turn KV-cache mutations: `evict_blocks`,
`evict_and_compact_tokens`, `scale_kv`, `affine_kv`, `copy_span_kv`) into an
`Inkling2MVCCPlan` that replays the exact live vLLM inference state in ONE
single-pass differentiable `FlexAttention` forward + backward pass:

  1. Shadow Columns: in-place KV edits (`scale_kv`, `affine_kv`, `copy_span_kv`)
     allocate differentiable shadow KV columns on only the affected layers/heads,
     preserving exact pre-edit K/V for earlier turns and post-edit K/V for later
     turns without sequential turn-by-turn replay.
  2. Physical Distance (`alive_dist`) & Log Scaling (`alive_pos`): tracks the
     exact compacted physical slot of every surviving KV column at every turn
     epoch `e`, so relative-bias `score_mod`, sliding-window `BlockMask`, and
     global-layer `log_scaling` match live vLLM post-eviction positions exactly.
  3. Short-Conv (`sconv`) Boundary Patch: precomputes per-lag source gather
     indices (`sconv_src_idx`) across all 4 Inkling 2 convolution streams
     (`k_sconv`, `v_sconv`, `post_attention_convolution`, `post_mlp_convolution`),
     modeling `InklingConvState`'s `SlidingWindowManager(W=kernel_size)` so
     post-eviction convolution taps match live vLLM bit-for-bit.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask
from torch.nn.attention.flex_attention import flex_attention as _flex_attention

from prime_rl.inference.vllm.kv_mutations.mutation_program import (
    AgentTraceProgram,
    MutationOp,
    MutationProgram,
    TurnSegment,
)
from prime_rl.inference.vllm.kv_mutations.mutation_program import (
    build_event_schedule as _build_dag_event_schedule,
)
from prime_rl.inference.vllm.kv_mutations.mutation_program import (
    program_agents as _normalize_program_agents,
)
from prime_rl.inference.vllm.kv_mutations.mutation_program import (
    segment_computed_length as _computed_length,
)
from prime_rl.trainer.models.inkling2.configuration_inkling2 import Inkling2TextConfig


# Dynamo caches guards by Python code object. Give each of the two MVCC
# graphs its own cache, separate from ordinary Inkling attention, whose
# score/mask closures have a different layout. Otherwise a failed guard
# can index the wrong closure, or exhaust the recompile budget and fall
# back to a dense eager score matrix on long sequences.
@torch.compile(dynamic=True)
def mvcc_flex_attention(query, key, value, **kwargs):
    return _flex_attention(query, key, value, **kwargs)


_DEFAULT_MVCC_FLEX_ATTENTION = mvcc_flex_attention


@torch.compile(dynamic=False)
def mvcc_flex_attention_static(query, key, value, **kwargs):
    return _flex_attention(query, key, value, **kwargs)


# Minimum epoch bucket for `kv_phys_pos` (`[1, E_bucket, S_kv_bucket]`) so rollouts
# with varying turn counts (1..64, covering max_turns=50) reuse one compiled static graph
# without mid-run shape jumps or recompiles.
MVCC_MIN_EPOCH_BUCKET = 64
# Minimum shadow-column bucket (128-aligned for flex_attention block masks) when shadow
# steps append columns beyond the base sequence length `S`.
MVCC_MIN_SHADOW_BUCKET = 512


def _bucket_epochs(num_epochs: int, min_bucket: int = MVCC_MIN_EPOCH_BUCKET) -> int:
    b = max(1, int(min_bucket))
    while b < num_epochs:
        b *= 2
    return b


def _bucket_kv_len(raw_kv_len: int, base_seq_len: int, min_shadow_bucket: int = MVCC_MIN_SHADOW_BUCKET) -> int:
    if raw_kv_len <= base_seq_len:
        return base_seq_len
    extra = raw_kv_len - base_seq_len
    b = max(128, int(min_shadow_bucket))
    while b < extra:
        b *= 2
    return base_seq_len + b


def segment_computed_tokens(seg: TurnSegment) -> list[int]:
    """Return the exact input tokens whose forward pass + KV cache vLLM computed in `seg`."""
    if seg.dropped_trailing_token and len(seg.generated_token_ids) > 0:
        return list(seg.input_token_ids) + list(seg.generated_token_ids[:-1])
    return list(seg.input_token_ids) + list(seg.generated_token_ids)


def _parked_length(program: MutationProgram, seg: TurnSegment) -> int:
    """Columns actually available to edits and forks apart from the trainer's query stream."""
    n = _computed_length(seg)
    # A terminal sample is included to align RL labels, but the controller
    # parks before processing it. Earlier bridged turns already exclude it.
    if (program.metadata.get("parked_excludes_last_sample") and seg.generated_token_ids
            and not seg.dropped_trailing_token):
        n -= 1
    return n


def program_total_computed_tokens(program: MutationProgram) -> int:
    if program.is_multi_agent():
        return sum(
            _computed_length(seg)
            for agent in program.agents
            for seg in agent.segments
        )
    return sum(_computed_length(seg) for seg in program.segments)


@dataclass
class ShadowStep:
    """One vectorized differentiable shadow-column append op on `[B, H_kv, T, D]`."""

    kind: Literal["affine", "copy_blend", "import_append", "zero"]
    src_indices: Tensor | None = None  # int64 [M] indices into current K/V buffer (-1 => zero for import_append)
    dst_indices: Tensor | None = None  # int64 [M] for copy_blend
    k_scale: float = 1.0
    v_scale: float = 1.0
    k_bias: float = 0.0
    v_bias: float = 0.0
    alpha: float = 1.0
    heads: tuple[int, ...] | None = None  # None => all KV heads
    detach: bool = False  # Option B stop-gradient toggle for cross-agent KV reads
    zero_count: int = 0  # used when kind == "zero"
    sconv_tp_layout: tuple[int, int] | None = None
    unique_indices: bool = False  # each gather has unique positions (checked on CPU by the planner)


def _accumulate_shadow_grad(prefix: Tensor, indices: Tensor, values: Tensor, unique: bool) -> None:
    if unique:
        prefix.index_add_(2, indices, values)
    else:
        # Match index_select backward for repeats. Adding directly to a nonzero prefix
        # would round the old gradient multiple times in low precision.
        prefix.add_(torch.zeros_like(prefix).index_add_(2, indices, values))


class _ReplayShadow(torch.autograd.Function):
    """Append linear KV edits once, then propagate gradients over their edges in reverse.

    A full-length cat/index_select graph for every edit copies or zeroes the entire
    original cache per step. The Jacobians here are constant, so the reverse pass only
    needs the index program, not the values of the original KV or the edited columns.
    """

    @staticmethod
    def forward(ctx, x: Tensor, steps, total: int, is_key: bool, head_masks) -> Tensor:
        b, h, n, d = x.shape
        result = x.new_empty(b, h, total, d)
        result[:, :, :n].copy_(x)
        ctx.steps, ctx.is_key, ctx.head_masks, ctx.base_len = steps, is_key, head_masks, n
        for step in steps:
            if step.kind == "zero":
                result[:, :, n : n + step.zero_count].zero_()
                n += step.zero_count
                continue
            mask = head_masks.get(step.heads)
            src = step.src_indices.to(x.device)
            prefix = result[:, :, :n]
            if step.kind == "import_append":
                valid = (src >= 0).view(1, 1, -1, 1)
                if mask is not None:
                    valid = valid & mask
                values = torch.where(valid, prefix.index_select(2, src.clamp_min(0)), 0.0)
            elif step.kind == "affine":
                base = prefix.index_select(2, src)
                scale = step.k_scale if is_key else step.v_scale
                bias = step.k_bias if is_key else step.v_bias
                values = base * scale
                if bias != 0.0:
                    values = values + bias
                if mask is not None:
                    values = torch.where(mask, values, base)
            else:
                values = prefix.index_select(2, src)
                if step.alpha != 1.0 or mask is not None:
                    dst = prefix.index_select(2, step.dst_indices.to(x.device))
                    if step.alpha != 1.0:
                        values = (1.0 - step.alpha) * dst + step.alpha * values
                    if mask is not None:
                        values = torch.where(mask, values, dst)
            result[:, :, n : n + src.numel()].copy_(values)
            n += src.numel()
        result[:, :, n:].zero_()
        ctx.raw_len = n
        return result

    @staticmethod
    def backward(ctx, grad: Tensor):
        n = ctx.raw_len
        adjoint = grad[:, :, :n].clone(memory_format=torch.contiguous_format)
        for step in reversed(ctx.steps):
            if step.kind == "zero":
                n -= step.zero_count
                continue
            mask = ctx.head_masks.get(step.heads)
            src = step.src_indices.to(grad.device)
            n -= src.numel()
            delta = adjoint[:, :, n : n + src.numel()]
            prefix = adjoint[:, :, :n]
            if step.kind == "affine":
                scale = step.k_scale if ctx.is_key else step.v_scale
                # Bound per-edit backward gain across the looped layers, preserving the forward value.
                update = delta * max(-2.0, min(2.0, scale))
                if mask is not None:
                    update = torch.where(mask, update, delta)
                _accumulate_shadow_grad(prefix, src, update, step.unique_indices)
            elif step.kind == "import_append":
                if not step.detach:
                    valid = (src >= 0).view(1, 1, -1, 1)
                    if mask is not None:
                        valid = valid & mask
                    _accumulate_shadow_grad(
                        prefix, src.clamp_min(0), torch.where(valid, delta, 0.0), step.unique_indices
                    )
            else:
                if step.alpha != 1.0 or mask is not None:
                    update = delta * (1.0 - step.alpha)
                    if mask is not None:
                        update = torch.where(mask, update, delta)
                    _accumulate_shadow_grad(prefix, step.dst_indices.to(grad.device), update, step.unique_indices)
                if not step.detach:
                    update = delta * step.alpha
                    if mask is not None:
                        update = torch.where(mask, update, 0.0)
                    _accumulate_shadow_grad(prefix, src, update, step.unique_indices)
        return adjoint[:, :, : ctx.base_len], None, None, None, None


@torch.compiler.disable
def _materialize_shadow_kv_eager(
    k: Tensor,
    v: Tensor,
    shadow_steps: Sequence[ShadowStep],
    total_kv_len: int,
    kv_head_indices: tuple[int, ...] | None = None,
) -> tuple[Tensor, Tensor]:
    """Keep data-dependent edit histories outside compiled decoder graphs."""
    heads = k.shape[1]
    if kv_head_indices is not None and len(kv_head_indices) != heads:
        raise ValueError(f"kv_head_indices length ({len(kv_head_indices)}) != local H_kv ({heads})")
    local = kv_head_indices if kv_head_indices is not None else tuple(range(heads))
    masks = {
        selected: torch.tensor([h in selected for h in local], device=k.device).view(1, heads, 1, 1)
        for selected in {s.heads for s in shadow_steps if s.heads is not None}
    }
    return (
        _ReplayShadow.apply(k, shadow_steps, total_kv_len, True, masks),
        _ReplayShadow.apply(v, shadow_steps, total_kv_len, False, masks),
    )


@dataclass
class LayerMVCCPlan:
    """Compiled MVCC attention schedule for a bucket of layers sharing the same edit history."""

    is_sliding: bool
    sliding_window: int | None
    total_kv_len: int
    shadow_steps: list[ShadowStep]
    q_epoch: Tensor  # int32 [1, S]
    q_phys_pos: Tensor  # int32 [1, S]
    kv_phys_pos: Tensor  # int32 [1, E_bucket, total_kv_len]
    block_mask: BlockMask
    has_shadow_steps: bool = False
    raw_kv_len: int = 0
    sequential_extent: int = 0  # verified unbroken relative-bias suffix in every epoch

    def __post_init__(self) -> None:
        self.has_shadow_steps = bool(self.shadow_steps)
        if self.raw_kv_len <= 0:
            self.raw_kv_len = self.total_kv_len

    def materialize_kv(
        self,
        k: Tensor,
        v: Tensor,
        *,
        kv_head_indices: tuple[int, ...] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Append differentiable shadow columns to `k, v` of shape `[B, H_kv, S, D]`.

        Under Ulysses context parallelism, `k` and `v` hold only this rank's local
        KV head slice; pass `kv_head_indices` with the corresponding global KV head
        IDs so head-scoped `ShadowStep` edits apply to the exact right local heads.
        """
        if not self.has_shadow_steps and k.shape[2] == self.total_kv_len:
            return k, v
        return _materialize_shadow_kv_eager(
            k, v, self.shadow_steps, self.total_kv_len, kv_head_indices=kv_head_indices
        )

    def make_score_mod(self, rel_logits: Tensor, rel_extent: int):
        # A clamped index makes every far-away key scatter its zero gradient
        # into the final bin. Spread those writes over the profile. Valid
        # distances still map to themselves, including at the wrap boundary.
        can_wrap = rel_extent > 0 and rel_extent & (rel_extent - 1) == 0
        sequential = can_wrap and self.sequential_extent >= rel_extent
        q_epoch = self.q_epoch
        q_phys_pos = self.q_phys_pos
        kv_phys_pos = self.kv_phys_pos

        def score_mod(score, b, h, q_idx, kv_idx):
            # Keep one closure layout across batches. The specialization
            # is a Python bool, so the unused path is removed at trace time.
            if sequential:
                dist = q_idx - kv_idx
            else:
                e = q_epoch[b, q_idx]
                dist = q_phys_pos[b, q_idx] - kv_phys_pos[b, e, kv_idx]
            valid = (dist >= 0) & (dist < rel_extent)
            idx = dist & (rel_extent - 1) if can_wrap else dist.clamp(0, rel_extent - 1)
            return score + rel_logits[b, q_idx, h, idx] * valid

        return score_mod


@dataclass
class SConvReplay:
    """Value-edited short-convolution streams at turn boundaries for one visit."""

    src_idx: Tensor
    steps: list[ShadowStep]
    total: int
    num_heads: int

    @torch.compiler.disable
    def materialize(self, x: Tensor, *, hidden_stream: bool = False) -> Tensor:
        """Replay the packed BF16 K, V, attention and MLP streams independently.

        The worker stores all four streams along the width of its single
        K-shaped cache. Rank-local head IDs repeat across K/V shards.
        A replicated hidden vector instead spans just one rank's heads.
        """
        b, n, width = x.shape
        h = self.num_heads
        cols = x.view(b, n, h, width // h).transpose(1, 2)
        steps = []
        masks = {}
        for step in self.steps:
            if step.heads is not None:
                tp, hidden_shards = step.sconv_tp_layout or (1, 1)
                if h % tp:
                    raise ValueError(f"{h} convolution heads cannot span {tp} TP ranks")
                if hidden_stream and hidden_shards == 1:
                    selected = tuple(i for i in range(h) if i // tp in step.heads)
                else:
                    selected = tuple(i for i in range(h) if i % (h // tp) in step.heads)
                if selected not in masks:
                    masks[selected] = torch.tensor([i in selected for i in range(h)], device=x.device).view(1, h, 1, 1)
                step = replace(step, heads=selected)
            steps.append(step)
        values = _ReplayShadow.apply(cols, steps, self.total, True, masks)
        return values.transpose(1, 2).reshape(b, self.total, width)


@dataclass
class SConvCPTaps:
    """Local tap indices into [local shard, gathered rows, optional shadow values]."""

    send_idx: Tensor
    local: Tensor | SConvReplay
    rank: int
    size: int


def _trim_sconv_steps(
    indices: np.ndarray, steps: list[ShadowStep], raw: int
) -> tuple[np.ndarray, list[ShadowStep], int]:
    """Keep only shadow values feeding convolution boundaries, including their dependencies.

    A detached fork may contain tens of thousands of columns. Only the last
    kernel_size - 1 are normally consumed, but any intervening edits can
    redirect a boundary tap to an older value.
    """
    if not steps:
        return indices, steps, raw
    base = indices.shape[1]
    needed = np.zeros(raw + 1, dtype=np.bool_)
    needed[indices[indices >= base]] = True
    kept = []
    end = raw
    for step in reversed(steps):
        count = step.zero_count if step.kind == "zero" else step.src_indices.numel()
        start = end - count
        rows = np.flatnonzero(needed[start:end])
        if rows.size:
            kept.append((step, rows))
            for vec in (step.src_indices, step.dst_indices):
                if vec is not None:
                    deps = vec.numpy()[rows]
                    needed[deps[deps >= base]] = True
        end = start
    used = np.flatnonzero(needed)
    if len(used) == raw - base:
        return indices, steps, raw
    mapping = np.arange(raw + 1, dtype=np.int64)
    mapping[used] = base + np.arange(len(used))
    mapping[-1] = -1
    result = []
    for step, rows in reversed(kept):
        if step.kind == "zero":
            result.append(replace(step, zero_count=int(rows.size)))
        else:
            src = torch.from_numpy(mapping[step.src_indices.numpy()[rows]])
            dst = None if step.dst_indices is None else torch.from_numpy(mapping[step.dst_indices.numpy()[rows]])
            result.append(replace(step, src_indices=src, dst_indices=dst))
    return mapping[indices], result, base + len(used)


def _plan_sconv_taps(
    indices: np.ndarray,
    steps: list[ShadowStep],
    raw: int,
    heads: int,
    size: int,
    rank: int,
    device: torch.device,
) -> Tensor | SConvReplay | SConvCPTaps:
    """All-gather only rows read by another shard or by a replicated shadow program.

    All consumers of a shared column, including its owner, read the gathered
    copy. Backward therefore still reduces the complete per-rank gradient in
    the original communication dtype. Negative indices remain zero taps.
    """
    total = indices.shape[-1]
    mapping = None
    send = None
    if size > 1:
        length = total // size
        shared = np.zeros(total, dtype=np.bool_)
        for owner in range(size):
            start = owner * length
            end = start + length
            cols = indices[:, start:end]
            shared[cols[((cols < start) | (cols >= end)) & (cols >= 0) & (cols < total)]] = True
        for step in steps:
            for vec in (step.src_indices, step.dst_indices):
                if vec is not None:
                    cols = vec.numpy()
                    shared[cols[(cols >= 0) & (cols < total)]] = True

        counts = shared.reshape(size, length).sum(axis=1)
        maximum = int(counts.max())
        width = 1 << (maximum - 1).bit_length() if maximum else 0
        # Keep the dense path for unusually broad dependencies and tiny shards.
        if width * size + length < total:
            offset = rank * length
            send = np.zeros(width, dtype=np.int64)
            send[:counts[rank]] = np.flatnonzero(shared[offset:offset + length])
            mapping = np.full(raw + 1, -1, dtype=np.int64)
            mapping[offset:offset + length] = np.arange(length)
            for owner in range(size):
                start = owner * length
                rows = np.flatnonzero(shared[start:start + length])
                mapping[start + rows] = length + owner * width + np.arange(len(rows))
            base = length + size * width
            mapping[total:raw] = base + np.arange(raw - total)
            raw = base + raw - total
            indices = mapping[indices[:, offset:offset + length]]

    def remap(vec: Tensor | None) -> Tensor | None:
        if vec is None:
            return None
        if mapping is not None:
            vec = torch.from_numpy(mapping[vec.numpy()])
        return vec.to(device)

    local = torch.from_numpy(indices).unsqueeze(1).to(device)
    if steps:
        steps = [
            replace(step, src_indices=remap(step.src_indices), dst_indices=remap(step.dst_indices))
            for step in steps
        ]
        local = SConvReplay(local, steps, raw, heads)
    if send is not None:
        return SConvCPTaps(torch.from_numpy(send).to(device), local, rank, size)
    return local


@dataclass
class Inkling2MVCCPlan:
    """Complete compiled MVCC plan attached to one packed `Inkling2ForCausalLM` / `Inkling2LoopForCausalLM` forward call."""

    position_ids: Tensor  # int64 [1, S] compacted physical positions (for global log_scaling)
    sconv_src_idx: Tensor  # int64 [K, 1, S] per-lag gather index (-1 => zero) for all 4 sconv streams
    layer_plans: list[LayerMVCCPlan]  # len == num_layer_visits (== num_hidden_layers when non-looped)
    metadata: dict[str, Any] = field(default_factory=dict)
    sconv_is_identity: bool = False  # True iff sconv_src_idx is bit-identical to sequential (t - lag) within each doc

    sconv_overrides: list[SConvReplay | SConvCPTaps | Tensor | None] = field(default_factory=list)

    def sconv_for_visit(self, visit: int) -> SConvReplay | SConvCPTaps | Tensor | None:
        return self.sconv_overrides[visit] if self.sconv_overrides else self.effective_sconv_src_idx

    @property
    def effective_sconv_src_idx(self) -> Tensor | None:
        """Return ``None`` when sconv taps match sequential ``t - lag`` (enabling the O(1) CP halo path)."""
        return None if self.sconv_is_identity else self.sconv_src_idx

    def for_visit(self, visit: int) -> LayerMVCCPlan:
        return self.layer_plans[visit]

    def for_layer(self, layer_idx: int) -> LayerMVCCPlan:
        return self.layer_plans[layer_idx]


def _op_applies_to_layer(
    op: MutationOp, layer_idx: int, is_sliding: bool, pass_idx: int = 0, *, sconv: bool = False
) -> bool:
    """Return True if a KV-value mutation op (`scale_kv`, `affine_kv`, `copy_span_kv`, `import_span_kv`) hits `(layer_idx, pass_idx)`."""
    scope = op.scope
    if sconv and scope not in ("sconv", "all"):
        return False
    if scope == "full_attn" and is_sliding:
        return False
    if scope == "swa_attn" and not is_sliding:
        return False
    if not sconv and scope == "sconv":
        return False
    if op.layer_ids is not None and layer_idx not in op.layer_ids:
        return False
    if op.passes is not None and pass_idx not in op.passes:
        return False
    return True


def _program_unit_block_size(prog: MutationProgram | None, default: int) -> int:
    """Resolve the authoritative `unit_block_size` for a single `MutationProgram`."""
    if prog is not None and isinstance(prog.metadata, dict):
        meta_ubs = prog.metadata.get("unit_block_size")
        if isinstance(meta_ubs, int) and meta_ubs > 0:
            return meta_ubs
    return int(default)


def _position_array(values: list[int] | None) -> np.ndarray:
    try:
        result = np.asarray(values or (), dtype=np.int64)
    except OverflowError:
        # Oversized Python integers are outside every valid sequence.
        result = np.fromiter((i if 0 <= i < 2**63 else -1 for i in map(int, values)), dtype=np.int64)
    if result.ndim != 1:
        raise ValueError("KV position lists must be one-dimensional")
    return result


def _distinct_columns(cols: np.ndarray) -> bool:
    return bool((cols[1:] > cols[:-1]).all()) or np.unique(cols).size == cols.size


def _surviving_positions(op: MutationOp, cur_len: int, unit_block_size: int) -> np.ndarray:
    """Return a physical-position mask for an eviction, shared across all layer visits."""
    keep = np.ones(cur_len, dtype=np.bool_)
    if op.op == "evict_blocks":
        max_evictable_blk = max(0, (cur_len - 1) // unit_block_size)
        blocks = _position_array(op.blocks)
        valid = blocks[(blocks >= 0) & (blocks < max_evictable_blk)]
        if valid.size:
            keep[: max_evictable_blk * unit_block_size].reshape(-1, unit_block_size)[valid] = False
        elif blocks.size:
            import logging

            logging.getLogger(__name__).warning(
                "MVCC evict_blocks dropped 0 positions for blocks=%s (cur_len=%d, unit_block_size=%d, max_evictable_blk=%d) — possible unit_block_size mismatch!",
                blocks[:5],
                cur_len,
                unit_block_size,
                max_evictable_blk,
            )
    else:
        positions = _position_array(op.positions)
        keep[positions[(positions >= 0) & (positions < cur_len)]] = False
    return keep


# Match the sparse block size used by FlexAttention and the non-MVCC model.
_MVCC_TILE = 128


def _mvcc_tiles(
    live_slices: list[tuple[int, int, int, np.ndarray]],
    q_len: int,
    kv_len: int,
    window: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify exact partial/full tiles without visiting every (query, key) pair.

    Each turn's queries are the final positions of its live KV sequence. A run of
    physically adjacent keys in one KV tile therefore sees an interval of query
    tiles. Range-add those intervals, then prefix-sum once. A query tile spanning
    multiple turns is full only if every fragment sees all keys in the KV tile.
    """
    b = _MVCC_TILE
    nq, nk = (q_len + b - 1) // b, (kv_len + b - 1) // b
    any_delta = np.zeros((nq + 1, nk), dtype=np.int32)
    full_delta = np.zeros_like(any_delta)
    fragments = np.zeros(nq, dtype=np.int32)

    for _, start, end, cols in live_slices:
        if end == start:
            continue
        first, stop = start // b, (end + b - 1) // b
        fragments[first:stop] += 1
        # A tile can occur more than once, e.g. when an edited span points to
        # shadow columns. Preserve physical order rather than sorting by column.
        tiles = cols // b
        cuts = np.concatenate(([0], np.flatnonzero(tiles[1:] != tiles[:-1]) + 1, [len(cols)]))
        key_tiles = tiles[cuts[:-1]]
        lengths = np.diff(cuts)
        # Map physical positions onto the query timeline of this turn only.
        lo = cuts[:-1] + (end - len(cols))
        hi = lo + lengths - 1

        # At least one key in the run is visible for queries in [lo, hi + window).
        begin = np.maximum(lo, start) // b
        after = stop if window is None else (np.minimum(hi + window, end) + b - 1) // b
        if window is not None:
            after = np.where(hi + window <= start, begin, after)
        np.add.at(any_delta, (begin, key_tiles), 1)
        np.subtract.at(any_delta, (after, key_tiles), 1)

        # Every key in the run is visible for queries in [hi, lo + window).
        # Only the intersection with this turn needs to fit, including ragged edges.
        begin = np.where(hi <= start, first, (hi + b - 1) // b)
        after = stop if window is None else np.where(lo + window >= end, stop, (lo + window) // b)
        after = np.maximum(begin, after)
        np.add.at(full_delta, (begin, key_tiles), lengths)
        np.subtract.at(full_delta, (after, key_tiles), lengths)

    np.cumsum(any_delta, axis=0, out=any_delta)
    np.cumsum(full_delta, axis=0, out=full_delta)
    full = full_delta[:-1] == fragments[:, None] * b
    if q_len % b:
        full[-1] = False
    return (any_delta[:-1] > 0) & ~full, full


def _sequential_suffix(
    live_slices: list[tuple[int, int, int, np.ndarray]], extent: int
) -> bool:
    """Are all keys within relative-bias range at their original distance?

    Within a turn new columns are consecutive. Checking the preceding
    extent - 1 live columns at its first query suffices for the entire turn.
    Older visible columns cannot be in that interval because live columns
    are unique, even when copied (a fresh shadow column is allocated).
    """
    if extent < 1:
        return False
    for _, start, end, live in live_slices:
        before = len(live) - (end - start)
        count = min(before, extent - 1)
        if count and not np.array_equal(live[before - count:before], np.arange(start - count, start)):
            return False
    return True


def _mvcc_block_mask(
    live_slices: list[tuple[int, int, int, np.ndarray]],
    q_epoch: Tensor,
    q_phys: Tensor,
    kv_phys: Tensor,
    q_doc: Tensor,
    kv_doc: Tensor,
    window: int | None,
) -> BlockMask:
    def mask_mod(b, h, q_idx, kv_idx):
        k = kv_phys[b, q_epoch[b, q_idx], kv_idx]
        q = q_phys[b, q_idx]
        alive = (q_doc[b, q_idx] == kv_doc[b, kv_idx]) & (k >= 0) & (q >= k)
        return alive if window is None else alive & (q - k < window)

    def ordered(tiles: Tensor) -> tuple[Tensor, Tensor]:
        # Stable order preserves the exact reduction order of FlexAttention.
        if tiles.device.type == "cpu":
            mask = tiles.numpy()
            counts = torch.from_numpy(mask.sum(axis=-1, dtype=np.int32))
            indices = torch.from_numpy(np.argsort(~mask, axis=-1, kind="stable").astype(np.int32))
        else:
            counts = tiles.sum(-1, dtype=torch.int32)
            indices = torch.argsort(tiles, dim=-1, descending=True, stable=True).to(
                torch.int32, memory_format=torch.contiguous_format
            )
        return counts[None, None], indices[None, None]

    lengths = (q_epoch.shape[1], kv_phys.shape[2])
    partial, full = (
        torch.from_numpy(mask).to(device=q_epoch.device, non_blocking=True)
        for mask in _mvcc_tiles(live_slices, *lengths, window)
    )
    if q_epoch.device.type != "cpu":
        partial, full = partial.int(), full.int()
    # We have both dense tile maps here. Construct the backward layout
    # directly before discarding them, avoiding a sparse-to-dense round trip.
    return BlockMask(
        lengths, *ordered(partial), *ordered(full), *ordered(partial.T), *ordered(full.T),
        BLOCK_SIZE=(_MVCC_TILE, _MVCC_TILE), mask_mod=mask_mod,
    )


def compile_inkling2_mvcc_plan(
    programs: Sequence[MutationProgram | None],
    seq_lens: Sequence[int],
    config: Inkling2TextConfig,
    *,
    unit_block_size: int = 64,
    device: torch.device | str = "cuda",
    pad_to_buckets: bool = True,
    cp_size: int = 1,
    cp_rank: int = 0,
) -> Inkling2MVCCPlan:
    """Compile packed single- or multi-agent DAG `MutationProgram`s into a single-pass `Inkling2MVCCPlan`."""
    if len(programs) != len(seq_lens):
        raise ValueError(f"Expected one program per document, got {len(programs)} programs and {len(seq_lens)} lengths")
    dev = torch.device(device)
    total_seq = int(sum(seq_lens))
    if cp_size < 1 or not 0 <= cp_rank < cp_size or total_seq % cp_size:
        raise ValueError(f"Invalid CP shard: {cp_rank=} {cp_size=} {total_seq=}")
    num_layers = int(config.num_hidden_layers)
    sconv_k = int(config.sconv_kernel_size)
    sliding_window = int(config.sliding_window_size)

    # 1. Global (layer-independent) eviction + fork + import_append + sconv timeline.
    q_phys_pos_np = np.zeros(total_seq, dtype=np.int32)
    q_epoch_np = np.zeros(total_seq, dtype=np.int32)
    q_doc_ids_np = np.zeros(total_seq, dtype=np.int32)
    sconv_src_np = np.full((sconv_k, total_seq), -1, dtype=np.int64)
    sconv_is_identity = True

    max_epochs = 1
    doc_offsets: list[int] = []
    cur_off = 0
    for sl in seq_lens:
        doc_offsets.append(cur_off)
        cur_off += int(sl)

    doc_schedules: list[
        tuple[
            list[tuple[Any, ...]],
            dict[tuple[str, int], tuple[int, int, int]],
            dict[str, AgentTraceProgram],
            dict[tuple[str, int], TurnSegment],
            int,
        ]
        | None
    ] = []

    def _needs_history(program: MutationProgram) -> bool:
        return bool(program.agents) or any(
            op.src_agent_id is not None for seg in program.segments for op in seg.edits_after_turn
        )

    # Checkpoints reference immutable arrays. Only forks and cross-agent imports
    # need random access to older checkpoints.
    empty = np.empty(0, dtype=np.int64)
    keep_masks: dict[tuple[int, int, int], np.ndarray] = {}
    # The journal owns these lists for the entire compile. Convert each at
    # most once, even when many visit-specific plans touch the same span.
    vectors: dict[int, np.ndarray] = {}

    def _positions(values: list[int] | None) -> np.ndarray:
        if not values:
            return empty
        key = id(values)
        if key not in vectors:
            vectors[key] = _position_array(values)
        return vectors[key]

    def _keep(op: MutationOp, length: int, block_size: int) -> np.ndarray:
        key = (id(op), length, block_size)
        if key not in keep_masks:
            keep_masks[key] = _surviving_positions(op, length, block_size)
        return keep_masks[key]

    def _sconv_snapshot_with_window(live: np.ndarray, first: int | None = None) -> np.ndarray:
        if first is None:
            first = max(0, (len(live) // sconv_k - 1) * sconv_k)
        if first == 0:
            return live
        snapshot = np.full_like(live, -1)
        snapshot[first:] = live[first:]
        return snapshot

    def _apply_sconv_op(
        live: np.ndarray,
        op: MutationOp,
        sconv_ckpts: dict[tuple[str, int, int], np.ndarray],
        segs_by_key: dict[tuple[str, int], TurnSegment],
        doc_ubs: int,
    ) -> np.ndarray:
        starts = op.sconv_starts
        if op.op in ("evict_blocks", "evict_and_compact_tokens"):
            keep = _keep(op, len(live), doc_ubs)
            if keep.all():
                return live
            return _sconv_snapshot_with_window(live, starts[1] if starts else None)[keep]
        if op.op == "import_span_kv" and (op.append or op.positions is None):
            src_positions = _positions(op.src_positions)
            if not src_positions.size:
                return live
            src_aid = op.src_agent_id
            src_tidx = op.src_turn_idx
            if src_aid is not None and src_tidx is not None:
                src_seg = segs_by_key[(src_aid, int(src_tidx))]
                ec = len(src_seg.edits_after_turn) if op.src_edit_idx is None else int(op.src_edit_idx)
                src_live = sconv_ckpts[(src_aid, int(src_tidx), ec)]
            else:
                src_live = live
            src_live = _sconv_snapshot_with_window(src_live, starts[0] if starts else None)
            appended = np.full(len(src_positions), -1, dtype=np.int64)
            if op.scope in ("all", "sconv"):
                valid = (src_positions >= 0) & (src_positions < len(src_live))
                appended[valid] = src_live[src_positions[valid]]
            return np.concatenate((live, appended))
        return live

    for doc_idx, (prog, sl) in enumerate(zip(programs, seq_lens)):
        base = doc_offsets[doc_idx]
        sl = int(sl)
        q_doc_ids_np[base : base + sl] = doc_idx

        has_content = prog is not None and (bool(prog.agents) or bool(prog.segments))
        if not has_content:
            doc_schedules.append(None)
            q_phys_pos_np[base : base + sl] = np.arange(sl, dtype=np.int32)
            q_epoch_np[base : base + sl] = 0
            for lag in range(sconv_k):
                if sl > lag:
                    sconv_src_np[lag, base + lag : base + sl] = np.arange(base, base + sl - lag, dtype=np.int64)
            continue

        assert prog is not None
        doc_ubs = _program_unit_block_size(prog, unit_block_size)
        sched = _build_dag_event_schedule(prog, base, sl)
        doc_schedules.append(sched)
        ordered_events, turn_layout, agents_by_id, segs_by_key, num_doc_epochs = sched
        max_epochs = max(max_epochs, num_doc_epochs)

        needs_history = _needs_history(prog)
        live_sconv_by_agent: dict[str, np.ndarray] = {}
        sconv_ckpts: dict[tuple[str, int, int], np.ndarray] = {}

        for ev in ordered_events:
            kind = ev[0]
            if kind == "fork":
                aid = ev[1]
                fspec = agents_by_id[aid].fork_from
                assert fspec is not None
                p_seg = segs_by_key[(fspec.parent_agent_id, int(fspec.parent_turn_idx))]
                ec = len(p_seg.edits_after_turn) if fspec.parent_edit_idx is None else int(fspec.parent_edit_idx)
                live = sconv_ckpts[(fspec.parent_agent_id, int(fspec.parent_turn_idx), ec)]
                for fop in fspec.fork_edits:
                    live = _apply_sconv_op(live, fop, sconv_ckpts, segs_by_key, doc_ubs)
                live_sconv_by_agent[aid] = live
            elif kind == "turn":
                aid, t_idx = ev[1], ev[2]
                live = live_sconv_by_agent.get(aid, empty)
                seg_start, seg_end, e_id = turn_layout[(aid, t_idx)]
                seg_len = seg_end - seg_start
                if seg_len > 0:
                    base_p = len(live)
                    q_phys_pos_np[seg_start:seg_end] = np.arange(base_p, base_p + seg_len, dtype=np.int32)
                    q_epoch_np[seg_start:seg_end] = e_id
                    sconv_src_np[0, seg_start:seg_end] = np.arange(seg_start, seg_end, dtype=np.int64)
                    for lag in range(1, sconv_k):
                        boundary = min(lag, seg_len)
                        for j in range(boundary):
                            g = seg_start + j
                            src_p = base_p + j - lag
                            src_g = live[src_p] if src_p >= 0 else -1
                            sconv_src_np[lag, g] = src_g
                            expected = (g - lag) if (g - lag) >= base else -1
                            if src_g != expected:
                                sconv_is_identity = False
                        if seg_len > lag:
                            sconv_src_np[lag, seg_start + lag : seg_end] = np.arange(
                                seg_start, seg_end - lag, dtype=np.int64
                            )
                    parked_end = seg_start + _parked_length(prog, segs_by_key[(aid, t_idx)])
                    live = np.concatenate((live, sconv_src_np[0, seg_start:parked_end]))
                live_sconv_by_agent[aid] = live
                if needs_history:
                    sconv_ckpts[(aid, t_idx, 0)] = live
            elif kind == "edit":
                aid, t_idx, e_i = ev[1], ev[2], ev[3]
                op = segs_by_key[(aid, t_idx)].edits_after_turn[e_i]
                live = _apply_sconv_op(live_sconv_by_agent[aid], op, sconv_ckpts, segs_by_key, doc_ubs)
                live_sconv_by_agent[aid] = live
                if needs_history:
                    sconv_ckpts[(aid, t_idx, e_i + 1)] = live

    q_phys_pos_cpu = torch.from_numpy(q_phys_pos_np)
    q_epoch_cpu = torch.from_numpy(q_epoch_np)
    q_doc_ids_cpu = torch.from_numpy(q_doc_ids_np)
    sconv_src_cpu = torch.from_numpy(sconv_src_np)

    # 2. Per-layer MVCC plan compilation, deduplicating both KV layouts (shared across
    #    full_attn and swa_attn when no layer-scoped edits exist) and BlockMasks.
    layer_is_sliding = [config.layer_types[i] == "hybrid_sliding" for i in range(num_layers)]
    num_visits = int(getattr(config, "num_layer_visits", num_layers))
    visit_specs: list[tuple[int, int]] = [(-1, 0)] * num_visits
    for lid in range(num_layers):
        vids = config.layer_visit_ids(lid) if hasattr(config, "layer_visit_ids") else (lid,)
        for pidx, vid in enumerate(vids):
            visit_specs[int(vid)] = (lid, pidx)

    # A norm-preserving merge emits one scale per layer/pass. Coefficients
    # and head masks change the values, but not which physical columns exist.
    # Group only adjacent affines with identical target positions. Cross-agent
    # checkpoints can observe intermediate states, so retain exact IDs for DAGs.
    affine_kinds = ("scale_kv", "affine_kv")
    value_ops: list[MutationOp] = []
    run_ids: list[int] = []
    has_window_edits = False
    share_affines = not any(prog and _needs_history(prog) for prog in programs)

    def _register_ops(edits: list[MutationOp]) -> None:
        nonlocal has_window_edits
        prev = None
        for op in edits:
            if op.op == "import_span_kv" or (op.swa_starts is not None and any(op.swa_starts)):
                has_window_edits = True
            if op.op in ("evict_blocks", "evict_and_compact_tokens"):
                prev = None
                continue
            affine = share_affines and op.op in affine_kinds
            if affine and prev is not None and op.positions == prev.positions:
                run_ids.append(run_ids[-1])
            else:
                run_ids.append(len(value_ops))
            value_ops.append(op)
            prev = op if affine else None

    for prog in programs:
        if prog is None:
            continue
        for agent in _normalize_program_agents(prog):
            if agent.fork_from:
                _register_ops(agent.fork_from.fork_edits)
            for seg in agent.segments:
                _register_ops(seg.edits_after_turn)

    has_runs = any(i != run for i, run in enumerate(run_ids))

    def _affine_step(op: MutationOp, indices: Tensor, layout: tuple[int, int] | None = None) -> ShadowStep:
        return ShadowStep(
            kind="affine",
            unique_indices=True,
            src_indices=indices,
            k_scale=float(op.k_scale),
            v_scale=float(op.v_scale),
            k_bias=float(op.k_bias) if op.op == "affine_kv" else 0.0,
            v_bias=float(op.v_bias) if op.op == "affine_kv" else 0.0,
            heads=tuple(int(h) for h in op.heads) if op.heads is not None else None,
            sconv_tp_layout=layout,
        )

    def _compile_columns(
        layer_idx: int, pass_idx: int, *, sconv: bool = False, bindings: list[tuple[int, int]] | None = None,
    ) -> tuple[list[ShadowStep], int, list[tuple[int, int]], list[tuple[int, int, int, np.ndarray]]]:
        """Replay the DAG into immutable live column lists, one per turn."""
        # Sparse convolution remapping uses CPU indices before a single transfer.
        index_device = torch.device("cpu") if sconv else dev
        is_s = layer_is_sliding[layer_idx] and not sconv
        window = sconv_k if sconv else sliding_window
        shadow_steps: list[ShadowStep] = []
        next_col = total_seq
        affine_count = 0

        shadow_docs: list[tuple[int, int]] = []
        epoch_live_slices: list[tuple[int, int, int, np.ndarray]] = []

        def _indices(columns: np.ndarray) -> Tensor:
            return torch.from_numpy(columns).to(index_device, non_blocking=True)

        def _reserve_shadow(doc: int, count: int) -> np.ndarray:
            nonlocal next_col
            shadow_docs.append((doc, count))
            next_col += count
            return np.arange(next_col - count, next_col, dtype=np.int64)

        def _apply_layer_op(
            live_cols: np.ndarray,
            op: MutationOp,
            doc_idx: int,
            owner: str,
            cols_ckpts: dict[tuple[str, int, int], np.ndarray],
            segs_by_key: dict[tuple[str, int], TurnSegment],
            doc_ubs: int,
        ) -> np.ndarray:
            starts = op.sconv_starts if sconv else op.swa_starts if is_s else None
            src_min, dst_min, after_min = starts or (0, 0, 0)
            if sconv and starts is None:
                src_min = dst_min = max(0, (len(live_cols) // sconv_k - 1) * sconv_k)
                after_min = len(live_cols)
            layout = tuple(op.sconv_tp_layout) if sconv and op.sconv_tp_layout else None
            if op.op in ("evict_blocks", "evict_and_compact_tokens"):
                keep = _keep(op, len(live_cols), doc_ubs)
                out = live_cols[keep]
                if dst_min:
                    # A surviving token from a retired page is zero when
                    # compaction or a window shift makes it readable again.
                    missing_end = int(np.count_nonzero(keep[:dst_min]))
                    first = min(after_min, max(0, len(out) - window + 1))
                    if first < missing_end:
                        count = missing_end - first
                        shadow_steps.append(ShadowStep(kind="zero", zero_count=count))
                        out[first:missing_end] = _reserve_shadow(doc_idx, count)
                return out

            if op.op in ("import_span_kv", "copy_span_kv"):
                importing = op.op == "import_span_kv"
                detach_source = importing and detach_cross and op.src_agent_id is not None and op.src_agent_id != owner
                src_pos = _positions(op.src_positions)
                if not src_pos.size:
                    return live_cols
                src_live = live_cols
                if importing and op.src_agent_id is not None and op.src_turn_idx is not None:
                    src_seg = segs_by_key[(op.src_agent_id, int(op.src_turn_idx))]
                    ec = len(src_seg.edits_after_turn) if op.src_edit_idx is None else int(op.src_edit_idx)
                    src_live = cols_ckpts[(op.src_agent_id, int(op.src_turn_idx), ec)]
                    if sconv and starts is None:
                        src_min = max(0, (len(src_live) // sconv_k - 1) * sconv_k)

                applies = _op_applies_to_layer(op, layer_idx, is_s, pass_idx=pass_idx, sconv=sconv)
                heads = tuple(int(h) for h in op.heads) if op.heads is not None else None
                if importing and (op.append or op.positions is None):
                    m = len(src_pos)
                    if not applies:
                        shadow_steps.append(ShadowStep(kind="zero", zero_count=m))
                    else:
                        if starts is None and is_s and sliding_window > 0 and len(src_live) > sliding_window:
                            src_min = ((len(src_live) - sliding_window) // doc_ubs) * doc_ubs
                        valid = (src_pos >= src_min) & (src_pos < len(src_live))
                        src_cols = np.full(m, -1, dtype=np.int64)
                        src_cols[valid] = src_live[src_pos[valid]]
                        shadow_steps.append(
                            ShadowStep(
                                kind="import_append",
                                unique_indices=_distinct_columns(src_cols),
                                src_indices=_indices(src_cols),
                                heads=heads,
                                sconv_tp_layout=layout,
                                detach=detach_source,
                            )
                        )
                    return np.concatenate((live_cols, _reserve_shadow(doc_idx, m)))
                if not applies:
                    return live_cols
                dst_pos = _positions(op.positions)
                length = min(len(src_pos), len(dst_pos))
                src_pos, dst_pos = src_pos[:length], dst_pos[:length]
                # A missing page skips the whole pair, never shift one
                # side relative to the other.
                valid = (src_pos >= src_min) & (src_pos < len(src_live))
                valid &= (dst_pos >= dst_min) & (dst_pos < len(live_cols))
                dst_pos = dst_pos[valid]
                if not dst_pos.size:
                    return live_cols
                src_cols = src_live[src_pos[valid]]
                dst_cols = live_cols[dst_pos]
                shadow_steps.append(
                    ShadowStep(
                        kind="copy_blend",
                        unique_indices=_distinct_columns(src_cols) and _distinct_columns(dst_cols),
                        src_indices=_indices(src_cols),
                        dst_indices=_indices(dst_cols),
                        alpha=float(op.alpha),
                        heads=heads,
                        sconv_tp_layout=layout,
                        detach=detach_source,
                    )
                )
                out = live_cols.copy()
                out[dst_pos] = _reserve_shadow(doc_idx, len(dst_pos))
                return out

            if not _op_applies_to_layer(op, layer_idx, is_s, pass_idx=pass_idx, sconv=sconv):
                return live_cols

            if op.op in affine_kinds:
                nonlocal affine_count
                ordinal = affine_count
                affine_count += 1
                positions = _positions(op.positions)
                pos_list = positions[(positions >= dst_min) & (positions < len(live_cols))]
                if not pos_list.size:
                    return live_cols
                if bindings is not None:
                    bindings.append((len(shadow_steps), ordinal))
                if not (pos_list[1:] > pos_list[:-1]).all():
                    pos_list = np.unique(pos_list)
                indices = _indices(live_cols[pos_list])
                shadow_steps.append(_affine_step(op, indices, layout))
                out = live_cols.copy()
                out[pos_list] = _reserve_shadow(doc_idx, len(pos_list))
                return out

            return live_cols

        for doc_idx, (prog, sl, sched) in enumerate(zip(programs, seq_lens, doc_schedules)):
            base = doc_offsets[doc_idx]
            sl = int(sl)

            if sched is None or prog is None:
                if sl > 0:
                    epoch_live_slices.append((0, base, base + sl, np.arange(base, base + sl, dtype=np.int64)))
                continue

            ordered_events, turn_layout, agents_by_id, segs_by_key, _ = sched
            doc_ubs = _program_unit_block_size(prog, unit_block_size)
            detach_cross = bool(prog.detach_cross_agent_kv)
            needs_history = _needs_history(prog)
            live_cols_by_agent: dict[str, np.ndarray] = {}
            cols_ckpts: dict[tuple[str, int, int], np.ndarray] = {}

            for ev in ordered_events:
                kind = ev[0]
                if kind == "fork":
                    aid = ev[1]
                    fspec = agents_by_id[aid].fork_from
                    assert fspec is not None
                    p_seg = segs_by_key[(fspec.parent_agent_id, int(fspec.parent_turn_idx))]
                    ec = len(p_seg.edits_after_turn) if fspec.parent_edit_idx is None else int(fspec.parent_edit_idx)
                    live = cols_ckpts[(fspec.parent_agent_id, int(fspec.parent_turn_idx), ec)]
                    if detach_cross and len(live):
                        # Option B stop-gradient across fork edge
                        shadow_steps.append(
                            ShadowStep(
                                kind="import_append",
                                unique_indices=True,
                                src_indices=_indices(live),
                                detach=True,
                            )
                        )
                        live = _reserve_shadow(doc_idx, len(live))
                    for fop in fspec.fork_edits:
                        live = _apply_layer_op(live, fop, doc_idx, aid, cols_ckpts, segs_by_key, doc_ubs)
                    live_cols_by_agent[aid] = live
                elif kind == "turn":
                    aid, t_idx = ev[1], ev[2]
                    live = live_cols_by_agent.get(aid, empty)
                    seg_start, seg_end, e_id = turn_layout[(aid, t_idx)]
                    parked_len = len(live) + _parked_length(prog, segs_by_key[(aid, t_idx)])
                    live = np.concatenate((live, np.arange(seg_start, seg_end, dtype=np.int64)))
                    if len(live):
                        epoch_live_slices.append((e_id, seg_start, seg_end, live))
                    # Keep training queries (including padding) in this epoch only.
                    # Future edits and DAG consumers see the real parked prefix.
                    if parked_len < len(live):
                        live = live[:parked_len]
                    live_cols_by_agent[aid] = live
                    if needs_history:
                        cols_ckpts[(aid, t_idx, 0)] = live
                elif kind == "edit":
                    aid, t_idx, e_i = ev[1], ev[2], ev[3]
                    op = segs_by_key[(aid, t_idx)].edits_after_turn[e_i]
                    live = _apply_layer_op(
                        live_cols_by_agent[aid], op, doc_idx, aid, cols_ckpts, segs_by_key, doc_ubs
                    )
                    live_cols_by_agent[aid] = live
                    if needs_history:
                        cols_ckpts[(aid, t_idx, e_i + 1)] = live

        return shadow_steps, next_col, shadow_docs, epoch_live_slices

    # The usual eviction/append path needs only shared, unedited tap
    # indices. A layer/head-scoped import, edited convolution value, or
    # detached DAG edge additionally needs the value history of this visit.
    needs_conv_values = any(
        op.scope in ("all", "sconv") and (
            op.op != "import_span_kv" or not (op.append or op.positions is None)
            or op.heads is not None or op.layer_ids is not None or op.passes is not None
        )
        for op in value_ops
    ) or any(prog and prog.detach_cross_agent_kv and _needs_history(prog) for prog in programs)
    sconv_overrides: list[SConvReplay | SConvCPTaps | Tensor | None] = []
    if needs_conv_values:
        conv_cache = {}
        for layer_idx, pass_idx in visit_specs:
            n_heads = int(config.swa_num_key_value_heads if layer_is_sliding[layer_idx] else config.num_key_value_heads)
            sig = n_heads, tuple(
                _op_applies_to_layer(op, layer_idx, False, pass_idx, sconv=True) for op in value_ops
            )
            if sig not in conv_cache:
                steps, raw, _, slices = _compile_columns(layer_idx, pass_idx, sconv=True)
                indices = sconv_src_np.copy()
                for _, start, end, live in slices:
                    before = len(live) - (end - start)
                    for lag in range(1, sconv_k):
                        for j in range(min(lag, end - start)):
                            source = before + j - lag
                            indices[lag, start + j] = live[source] if source >= 0 else -1
                indices, steps, raw = _trim_sconv_steps(indices, steps, raw)
                if not steps and sconv_is_identity and np.array_equal(indices, sconv_src_np):
                    conv_cache[sig] = None
                else:
                    conv_cache[sig] = _plan_sconv_taps(indices, steps, raw, n_heads, cp_size, cp_rank, dev)
            sconv_overrides.append(conv_cache[sig])
    elif cp_size > 1 and not sconv_is_identity:
        shared = _plan_sconv_taps(sconv_src_np, [], total_seq, 1, cp_size, cp_rank, dev)
        sconv_overrides = [shared] * len(visit_specs)

    q_epoch_gpu = q_epoch_cpu.unsqueeze(0).to(dev, non_blocking=True)
    q_phys_pos_gpu = q_phys_pos_cpu.unsqueeze(0).to(dev, non_blocking=True)
    q_doc_ids_gpu = q_doc_ids_cpu.unsqueeze(0).to(dev, non_blocking=True)

    layout_cache: dict[tuple, tuple[Tensor, Tensor, list[ShadowStep], int, int, list[tuple[int, int, int, np.ndarray]]]] = {}
    plan_cache: dict[tuple, LayerMVCCPlan] = {}
    bindings_by_layout: dict[tuple, list[tuple[int, int]]] = {}
    mask_cache: dict[tuple, tuple[BlockMask, int]] = {}
    layer_plans: list[LayerMVCCPlan] = []

    for visit_idx, (layer_idx, pass_idx) in enumerate(visit_specs):
        is_s = layer_is_sliding[layer_idx]
        applied = tuple(i for i, op in enumerate(value_ops) if _op_applies_to_layer(op, layer_idx, is_s, pass_idx))
        plan_sig = (is_s, applied)
        if plan_sig in plan_cache:
            layer_plans.append(plan_cache[plan_sig])
            continue

        geometry = applied
        if has_runs:
            geometry = tuple(
                (run_ids[i], value_ops[i].swa_starts[1] if is_s and value_ops[i].swa_starts else 0)
                for i in applied
            )
        layout_sig = (is_s if has_window_edits else None, geometry)
        if layout_sig in layout_cache:
            kv_phys_pos_gpu, kv_doc_ids_gpu, shadow_steps, total_kv_len, raw_kv_len, epoch_live_slices = layout_cache[layout_sig]
            if has_runs:
                affines = [value_ops[i] for i in applied if value_ops[i].op in affine_kinds]
                shadow_steps = list(shadow_steps)
                for step_idx, ordinal in bindings_by_layout[layout_sig]:
                    shadow_steps[step_idx] = _affine_step(affines[ordinal], shadow_steps[step_idx].src_indices)
        else:
            bindings = bindings_by_layout.setdefault(layout_sig, []) if has_runs else None
            shadow_steps, raw_kv_len, shadow_docs, epoch_live_slices = _compile_columns(
                layer_idx, pass_idx, bindings=bindings
            )
            bucketed_epochs = _bucket_epochs(max_epochs) if pad_to_buckets else max_epochs
            total_kv_len = _bucket_kv_len(raw_kv_len, total_seq) if pad_to_buckets else raw_kv_len
            host_epochs = max_epochs if dev.type == "cuda" else bucketed_epochs
            kv_phys_pos_np = np.full((host_epochs, total_kv_len), -1, dtype=np.int32)
            for e_idx, _, _, cols_arr in epoch_live_slices:
                kv_phys_pos_np[e_idx, cols_arr] = np.arange(cols_arr.size, dtype=np.int32)

            # Padding epochs stabilize compiler guards but never contain
            # positions. Initialize them locally instead of transferring them.
            positions = torch.from_numpy(kv_phys_pos_np).unsqueeze(0)
            if host_epochs < bucketed_epochs:
                kv_phys_pos_gpu = torch.full((1, bucketed_epochs, total_kv_len), -1, dtype=torch.int32, device=dev)
                kv_phys_pos_gpu[:, :host_epochs].copy_(positions, non_blocking=True)
            else:
                kv_phys_pos_gpu = positions.to(dev, non_blocking=True)
            if total_kv_len == total_seq:
                kv_doc_ids_gpu = q_doc_ids_gpu
            else:
                docs = np.full(total_kv_len, -1, dtype=np.int32)
                docs[:total_seq] = q_doc_ids_np
                offset = total_seq
                for doc, count in shadow_docs:
                    docs[offset : offset + count] = doc
                    offset += count
                kv_doc_ids_gpu = torch.from_numpy(docs).unsqueeze(0).to(dev, non_blocking=True)
            layout_cache[layout_sig] = (kv_phys_pos_gpu, kv_doc_ids_gpu, shadow_steps, total_kv_len, raw_kv_len, epoch_live_slices)

        win = sliding_window if is_s else None

        mask_key = (win, layout_sig)
        if mask_key not in mask_cache:
            extent = sliding_window if is_s else int(getattr(config, "rel_extent", 0))
            sequential = _sequential_suffix(epoch_live_slices, extent)
            block_mask = _mvcc_block_mask(
                epoch_live_slices, q_epoch_gpu, q_phys_pos_gpu, kv_phys_pos_gpu, q_doc_ids_gpu, kv_doc_ids_gpu, win,
            )
            mask_cache[mask_key] = (block_mask, extent if sequential else 0)
        block_mask, sequential_extent = mask_cache[mask_key]

        lp = LayerMVCCPlan(
            is_sliding=is_s,
            sliding_window=win,
            total_kv_len=total_kv_len,
            shadow_steps=shadow_steps,
            q_epoch=q_epoch_gpu,
            q_phys_pos=q_phys_pos_gpu,
            kv_phys_pos=kv_phys_pos_gpu,
            block_mask=block_mask,
            raw_kv_len=raw_kv_len,
            sequential_extent=sequential_extent,
        )
        plan_cache[plan_sig] = lp
        layer_plans.append(lp)

    return Inkling2MVCCPlan(
        position_ids=q_phys_pos_cpu.to(torch.long).unsqueeze(0).to(dev, non_blocking=True),
        sconv_src_idx=sconv_src_cpu.unsqueeze(1).to(dev, non_blocking=True),  # [K, 1, S]
        layer_plans=layer_plans,
        sconv_is_identity=sconv_is_identity,
        sconv_overrides=sconv_overrides,
        metadata={
            "total_seq": total_seq,
            "num_docs": len(seq_lens),
            "max_epochs": max_epochs,
            "bucketed_epochs": _bucket_epochs(max_epochs) if pad_to_buckets else max_epochs,
            "unique_layer_plans": len(plan_cache),
            "unique_kv_layouts": len(layout_cache),
            "sconv_is_identity": sconv_is_identity,
            "max_kv_len": max(lp.total_kv_len for lp in layer_plans),
            "raw_max_kv_len": max(lp.raw_kv_len for lp in layer_plans),
            "total_shadow_cols": sum(lp.raw_kv_len - total_seq for lp in plan_cache.values()),
        },
    )


@dataclass
class PackedMVCCBatch:
    """Packed micro-batch built from multi-turn `MutationProgram` rollouts."""

    input_ids: Tensor  # [1, S]
    position_ids: Tensor  # [1, S] compacted physical positions
    labels: Tensor  # [1, S] exact next-token target (including each turn's trailing token!)
    loss_mask: Tensor  # bool [1, S] True on generated-token prediction positions
    rollout_logprobs: Tensor  # float32 [1, S] vLLM rollout logprobs at loss_mask positions
    seq_lens: Tensor  # int64 [num_docs]
    mvcc_plan: Inkling2MVCCPlan
    turn_spans: list[list[tuple[int, int, int]]]  # per doc: list of (start, end, gen_start_pred_idx)


def build_packed_mvcc_batch(
    programs: Sequence[MutationProgram],
    config: Inkling2TextConfig,
    *,
    unit_block_size: int = 64,
    device: torch.device | str = "cuda",
) -> PackedMVCCBatch:
    """Pack one or more `MutationProgram`s into a training micro-batch + `Inkling2MVCCPlan`."""
    dev = torch.device(device)
    seq_lens_list = [program_total_computed_tokens(prog) for prog in programs]
    if not seq_lens_list or min(seq_lens_list) <= 0:
        raise ValueError("Each packed MVCC document must contain at least one computed token")
    total = sum(seq_lens_list)
    input_ids = np.empty(total, dtype=np.int64)
    labels = np.zeros(total, dtype=np.int64)
    mask = np.zeros(total, dtype=np.bool_)
    logprobs = np.zeros(total, dtype=np.float32)
    turn_spans: list[list[tuple[int, int, int]]] = []
    start = 0
    for prog in programs:
        doc_spans = []
        # Match build_event_schedule's physical packing order. Topological
        # execution order can differ, e.g. a parent reading a later child.
        for agent in _normalize_program_agents(prog):
            for seg in agent.segments:
                n_in = len(seg.input_token_ids)
                n_gen = len(seg.generated_token_ids)
                if n_in == 0:
                    raise ValueError(f"Missing prediction context for {agent.agent_id} turn {seg.turn_idx}")
                if len(seg.rollout_logprobs) != n_gen:
                    raise ValueError(f"Missing or extra rollout logprobs for {agent.agent_id} turn {seg.turn_idx}")
                end = start + _computed_length(seg)
                split = start + n_in
                pred = split - 1
                input_ids[start:split] = seg.input_token_ids
                input_ids[split:end] = seg.generated_token_ids[: end - split]
                labels[start : end - 1] = input_ids[start + 1 : end]
                # Keep the dropped sample as a target, never a KV column.
                # Otherwise its own row is unscored and cannot predict itself.
                if n_gen and seg.dropped_trailing_token:
                    labels[end - 1] = seg.generated_token_ids[-1]
                mask[pred : pred + n_gen] = True
                logprobs[pred : pred + n_gen] = seg.rollout_logprobs
                doc_spans.append((start, end, pred))
                start = end
        turn_spans.append(doc_spans)
    if not np.isfinite(logprobs).all():
        raise ValueError("Non-finite rollout logprobs in packed MVCC batch")

    mvcc_plan = compile_inkling2_mvcc_plan(
        programs,
        seq_lens_list,
        config,
        unit_block_size=unit_block_size,
        device=dev,
    )

    return PackedMVCCBatch(
        input_ids=torch.from_numpy(input_ids[None]).to(dev, non_blocking=True),
        position_ids=mvcc_plan.position_ids,
        labels=torch.from_numpy(labels[None]).to(dev, non_blocking=True),
        loss_mask=torch.from_numpy(mask[None]).to(dev, non_blocking=True),
        rollout_logprobs=torch.from_numpy(logprobs[None]).to(dev, non_blocking=True),
        seq_lens=torch.tensor(seq_lens_list, dtype=torch.long, device=dev),
        mvcc_plan=mvcc_plan,
        turn_spans=turn_spans,
    )
