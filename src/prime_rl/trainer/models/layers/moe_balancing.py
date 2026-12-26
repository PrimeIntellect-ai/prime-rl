"""Load-balancing math and custom ops for MoE routers.

Implements:
- Auxiliary-loss-free bias updates (Wang et al. 2024 / DeepSeek-V3)
- Soft-clamped Momentum Expert Bias Updates (SMEBU, Arcee Trinity Large, arXiv 2602.17004)
- Quantile Balancing: Histogram QB-H (Kimi K3) and Exact QB-E (arXiv 2609.28053)
- Optional auxiliary routing losses: DeepSeek-V3 / Trinity sequence-wise balance loss and Load-Error Injection (LEI)
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol

if TYPE_CHECKING:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
else:
    try:
        import triton
        import triton.language as tl

        _TRITON_AVAILABLE = True
    except ImportError:
        triton = None
        tl = None
        _TRITON_AVAILABLE = False


@torch.library.custom_op("prime_rl::record_quantile_histogram", mutates_args=("hist",))
def record_quantile_histogram(hist: torch.Tensor, grid: torch.Tensor, values: torch.Tensor) -> None:
    """Add each expert's ``values`` (``(tokens, num_experts)``) to its row of ``hist`` (``(num_experts, bins)``) on
    ``grid = [lo, hi]``; finite/infinite values outside the grid count in the edge bins, and NaN values (or degenerate
    grids where ``hi <= lo`` or non-finite) are skipped."""
    num_experts, bins = hist.shape
    lo, hi = grid[0], grid[1]
    scale = bins / (hi - lo)
    scaled = (values - lo) * scale
    valid = ~torch.isnan(scaled) & torch.isfinite(scale) & (scale > 0)
    index = torch.where(valid, scaled, 0.0).floor().clamp_(0, bins - 1).long()
    index += torch.arange(num_experts, device=index.device) * bins
    # scatter_add_ instead of bincount: CUDA bincount reads its input's maximum to the host, one sync per call.
    hist.view(-1).scatter_add_(0, index.view(-1), valid.view(-1).to(dtype=hist.dtype))


@record_quantile_histogram.register_fake
def _(hist: torch.Tensor, grid: torch.Tensor, values: torch.Tensor) -> None:
    return None


if _TRITON_AVAILABLE:

    @triton.jit
    def _quantile_histogram_kernel(values_ptr, hist_ptr, lo_ptr, scale_ptr, tokens, NUM_EXPERTS: tl.constexpr, BINS):
        """Count one token's ``values`` (one per expert) in the experts' rows of ``hist``, binned as
        ``record_quantile_histogram`` bins them."""
        token = tl.program_id(0)
        experts = tl.arange(0, NUM_EXPERTS)
        values = tl.load(values_ptr + token.to(tl.int64) * NUM_EXPERTS + experts)
        lo = tl.load(lo_ptr)
        scale = tl.load(scale_ptr)
        scaled = (values - lo) * scale
        valid = (scaled == scaled) & (scale > 0.0) & (scale < float("inf"))
        index = tl.floor(tl.where(valid, scaled, 0.0))
        index = tl.minimum(tl.maximum(index, 0.0), BINS - 1.0).to(tl.int32)
        tl.atomic_add(hist_ptr + experts * BINS + index, 1, mask=valid, sem="relaxed")


@torch.library.custom_op("prime_rl::record_quantile_histogram_fused", mutates_args=("hist",))
def record_quantile_histogram_fused(hist: torch.Tensor, grid: torch.Tensor, values: torch.Tensor) -> None:
    """``record_quantile_histogram`` in one kernel on CUDA (identical counts): each value's bin is computed in
    registers and counted with an atomic add, instead of a pass per elementwise op over int64 indices and a scatter."""
    num_experts, bins = hist.shape
    if not _TRITON_AVAILABLE or not values.is_cuda or num_experts != triton.next_power_of_2(num_experts):
        record_quantile_histogram(hist, grid, values)
        return
    lo, hi = grid[0], grid[1]
    scale = bins / (hi - lo)
    values = values.contiguous()
    _quantile_histogram_kernel[(values.shape[0],)](
        values, hist, lo, scale, values.shape[0], NUM_EXPERTS=num_experts, BINS=bins, num_warps=4
    )


@record_quantile_histogram_fused.register_fake
def _(hist: torch.Tensor, grid: torch.Tensor, values: torch.Tensor) -> None:
    return None


@torch.library.custom_op("prime_rl::record_quantile_counts", mutates_args=("counts",))
def record_quantile_counts(counts: torch.Tensor, keys: torch.Tensor) -> None:
    """Count each expert's ``keys`` (``(tokens, num_experts)``, ``bf16_order_keys``) in its row of ``counts``
    (``(num_experts, 2**16)``)."""
    index = keys + torch.arange(counts.shape[0], device=keys.device) * counts.shape[1]
    counts.view(-1).scatter_add_(0, index.view(-1), torch.ones_like(index.view(-1), dtype=counts.dtype))


@record_quantile_counts.register_fake
def _(counts: torch.Tensor, keys: torch.Tensor) -> None:
    return None


@torch.library.custom_op("prime_rl::record_seq_balance_stats", mutates_args=("stats",))
def record_seq_balance_stats(stats: torch.Tensor, balance_sum: torch.Tensor, row_count: torch.Tensor) -> None:
    """Accumulate ``[sum(balance), row_count]`` into the 2-element ``stats`` buffer."""
    stats[0].add_(balance_sum.to(stats.dtype))
    stats[1].add_(row_count.to(stats.dtype))


@record_seq_balance_stats.register_fake
def _(stats: torch.Tensor, balance_sum: torch.Tensor, row_count: torch.Tensor) -> None:
    return None


class AuxLossInjection(torch.autograd.Function):
    """Identity on ``output`` in the forward pass; the backward pass also gives ``aux_loss`` gradient 1, as if
    ``aux_loss`` had been added to the micro-batch's summed token loss. Keeps auxiliary losses inside the compiled,
    checkpointed block instead of storing them on the module."""

    @staticmethod
    def forward(ctx, output: torch.Tensor, aux_loss: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.aux_dtype = aux_loss.dtype
        return output.view_as(output)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        return grad_output, torch.ones((), device=grad_output.device, dtype=ctx.aux_dtype)


def aux_loss_free_bias_update(
    selection_bias: torch.Tensor,
    expert_counts: torch.Tensor,
    update_rate: float,
    center_bias: bool = True,
) -> torch.Tensor:
    """Auxiliary-loss-free bias update (Wang et al. 2024 / DeepSeek-V3 / Trinity Mini Eqs. 19-22).

    Updates ``b_i <- b_i + update_rate * sign(mean(n) - n_i)`` and optionally subtracts ``mean(b)``.
    Leaves ``selection_bias`` unchanged if ``expert_counts`` sums to zero.
    """
    counts = expert_counts.to(dtype=selection_bias.dtype)
    total = counts.sum()
    mean = counts.mean()
    updated = selection_bias + update_rate * torch.sign(mean - counts)
    if center_bias:
        updated = updated - updated.mean()
    return torch.where(total > 0, updated, selection_bias)


def smebu_bias_update(
    selection_bias: torch.Tensor,
    momentum_buffer: torch.Tensor,
    expert_counts: torch.Tensor,
    update_rate: float,
    momentum: float,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft-clamped Momentum Expert Bias Update (SMEBU, Arcee Trinity Large, arXiv 2602.17004, Eqs. 23-28).

    Computes normalized load violations ``v_i = (mean - n_i) / mean``, soft-clamps via
    ``v_tilde_i = tanh(scale * v_i)``, mean-centers ``delta_i = update_rate * v_tilde_i``, smooths via
    ``m_i <- momentum * m_i + (1 - momentum) * delta_i``, and updates ``b_i <- b_i + m_i``.
    Leaves ``(selection_bias, momentum_buffer)`` unchanged if ``expert_counts`` sums to zero.
    """
    counts = expert_counts.to(dtype=selection_bias.dtype)
    total = counts.sum()
    mean = counts.mean().clamp(min=1e-12)
    violation = (mean - counts) / mean
    delta = update_rate * torch.tanh(scale * violation)
    delta = delta - delta.mean()
    new_momentum = momentum * momentum_buffer + (1.0 - momentum) * delta
    updated = selection_bias + new_momentum
    has_tokens = total > 0
    return (
        torch.where(has_tokens, updated, selection_bias),
        torch.where(has_tokens, new_momentum, momentum_buffer),
    )


def histogram_grid(selection_bias: torch.Tensor) -> torch.Tensor:
    """The histogram estimator's range (Kimi K3, appendix D): with scores in ``(0, 1)``, every required bias lies in
    ``[b_min - 1, b_max + 1]`` of the current selection biases, so the grid follows the biases as they spread."""
    return torch.stack([selection_bias.min() - 1, selection_bias.max() + 1])


def histogram_quantile_biases(hist: torch.Tensor, grid: torch.Tensor, top_k: int) -> torch.Tensor:
    """Each expert's ``top_k / num_experts`` quantile of the required biases counted in ``hist`` (``(num_experts,
    bins)`` on ``grid = [lo, hi]``), mean-centred (Kimi K3, appendix D): the first bin whose cumulative count reaches
    the target ``q`` plus linear interpolation inside it. ``q`` comes from each expert's own count, so a forward
    recomputed under activation checkpointing leaves the result unchanged."""
    num_experts, bins = hist.shape
    cumulative = hist.cumsum(dim=1)
    target = cumulative[:, -1] * top_k / num_experts
    selected = (cumulative < target.ceil()[:, None]).sum(dim=1).clamp(max=bins - 1)[:, None]
    inside = hist.gather(1, selected)
    below = cumulative.gather(1, selected) - inside
    fraction = ((target[:, None] - below) / inside.clamp(min=1)).clamp(0, 1)
    lo, hi = grid
    biases = (lo + (selected + fraction) * (hi - lo) / bins).squeeze(1)
    return biases - biases.mean()


def bf16_order_keys(values: torch.Tensor) -> torch.Tensor:
    """``values`` rounded to BF16, as 16-bit integer keys in the same order: positive values with the sign bit set,
    negative values with all bits flipped."""
    bits = values.to(torch.bfloat16).view(torch.int16).long() & 0xFFFF
    return torch.where(bits >= 0x8000, 0xFFFF - bits, bits + 0x8000)


def bf16_from_order_keys(keys: torch.Tensor) -> torch.Tensor:
    """The values of ``bf16_order_keys``, in float32."""
    bits = torch.where(keys >= 0x8000, keys - 0x8000, 0xFFFF - keys)
    return torch.where(bits >= 0x8000, bits - 0x10000, bits).to(torch.int16).view(torch.bfloat16).float()


def select_bin(counts: torch.Tensor, rank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The bin of each row of ``counts`` that holds the row's ``rank``-th smallest value (1-based), and that value's
    rank within the bin."""
    cumulative = counts.cumsum(dim=-1)
    index = (cumulative < rank.unsqueeze(-1)).sum(dim=-1).clamp(max=counts.shape[-1] - 1).unsqueeze(-1)
    below = cumulative.gather(-1, index) - counts.gather(-1, index)
    return index.squeeze(-1), rank - below.squeeze(-1)


def exact_quantile_biases(
    counts: list[torch.Tensor], top_k: int, all_reduce: Callable[[torch.Tensor], object]
) -> torch.Tensor:
    """Exact Quantile Balancing (arXiv 2609.28053, Algorithm 1): for every layer, each expert's ``ceil(T * top_k /
    num_experts)``-th smallest required bias of the step's ``T`` tokens, exact in BF16, mean-centred over the experts
    (``(layers, num_experts)``). ``counts`` are this rank's ``(num_experts, 2**16)`` counts per BF16 value in key order
    (``bf16_order_keys``), one per layer. Radix selection finds the value with two ``all_reduce`` sums of 256 counts per
    expert: its high byte, then its low byte within it."""
    num_experts = counts[0].shape[0]
    bins = [layer_counts.view(num_experts, 256, 256) for layer_counts in counts]
    coarse = torch.stack([layer_bins.sum(dim=-1, dtype=torch.int64) for layer_bins in bins])
    all_reduce(coarse)
    rank = (coarse.sum(dim=-1) * top_k + num_experts - 1) // num_experts
    high, rank = select_bin(coarse, rank)
    experts = torch.arange(num_experts, device=coarse.device)
    fine = torch.stack([layer_bins[experts, layer_high] for layer_bins, layer_high in zip(bins, high)]).long()
    all_reduce(fine)
    low, _ = select_bin(fine, rank)
    biases = bf16_from_order_keys(high * 256 + low)
    return biases - biases.mean(dim=-1, keepdim=True)


def sequence_balance(
    scores: torch.Tensor, selected_experts: torch.Tensor, num_rows: int, cp_group: dist.ProcessGroup | None = None
) -> torch.Tensor:
    """DeepSeek-V3 / Trinity Large's sequence-wise balance loss without its coefficient, per row: ``sum_i f_i P_i``
    with ``f_i`` the row's share of expert ``i``'s selections times ``num_experts / top_k`` (1 when balanced) and
    ``P_i`` its mean score normalized over all experts. 1 for a balanced row, up to ``num_experts / top_k``.

    When ``cp_group`` is None and ``scores.shape[0]`` is not divisible by ``num_rows`` (e.g. unpadded SFT batches with
    ``pad_to_seq_len=False``), treats the micro-batch as a single row.
    """
    num_experts = scores.shape[1]
    if cp_group is None:
        local_rows = num_rows if scores.shape[0] % num_rows == 0 else 1
        shards = 1
    else:
        local_rows = 1
        shards = dist.get_world_size(cp_group) // num_rows
    selections = selected_experts.view(local_rows, -1)
    counts = torch.zeros(local_rows, num_experts, device=scores.device).scatter_add_(
        1, selections, torch.ones_like(selections, dtype=torch.float32)
    )
    # A token whose scores all underflow to 0 (every sigmoid logit below ~-88) would give 0/0. Its zero scores are
    # divided by 1 instead: its term is 0 and its gradient finite; a token with a positive sum is bitwise unchanged.
    total = scores.sum(dim=-1, keepdim=True)
    total = torch.where(total > 0, total, torch.ones_like(total))
    p = (scores / total).view(local_rows, -1, num_experts).mean(dim=1) / shards
    if cp_group is not None:
        held = (torch.arange(num_rows, device=scores.device) == dist.get_rank(cp_group) // shards).float()[:, None]
        counts, p = funcol.all_reduce(held * counts, "sum", cp_group), held * p
    f = counts * (num_experts / (selections.shape[1] * shards))
    return (f * p).sum(dim=-1)


def load_error_injection(
    scores: torch.Tensor, tokens_per_expert: torch.Tensor, top_k: int, bound: float
) -> torch.Tensor:
    """Load-Error Injection (arXiv 2609.28053, eqs. 9-10): a term whose gradient with respect to every token's score
    of expert ``e`` is the expert's relative load error in this batch, ``f_e / (top_k * T / num_experts) - 1``, scaled
    by ``tanh(xi) / xi`` with ``xi = max_e |error_e| / bound``. Only its gradient matters; the routing is unchanged."""
    num_tokens, num_experts = scores.shape
    with torch.no_grad():
        error = tokens_per_expert * (num_experts / (top_k * max(num_tokens, 1))) - 1
        xi = error.abs().amax() / bound
        error = error * torch.where(xi > 0, torch.tanh(xi) / xi.clamp(min=1e-12), 1.0)
    return (error * scores.sum(dim=0)).sum()
