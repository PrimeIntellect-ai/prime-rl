from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn as nn

from prime_rl.trainer.distributed.collectives import all_gather
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.configs.components.trainer.model import TrainerModelConfig
    from prime_rl.trainer.parallel_dims import ParallelDims


@dataclass(frozen=True)
class CPContext:
    """Context-parallel topology, shared by every module that consumes it."""

    cp_group: dist.ProcessGroup | None = None
    cp_rank: int = 0
    cp_world_size: int = 1
    # Each rank holds two of the row's `2 * cp_world_size` chunks rather than one of `cp_world_size`
    # (`cp_chunk_spans`), so causal attention costs every rank the same.
    balanced: bool = False

    @property
    def cp_enabled(self) -> bool:
        return self.cp_world_size > 1


def setup_context_parallel(model: nn.Module, config: TrainerModelConfig, parallel_dims: ParallelDims) -> None:
    # The trainer leaves multimodal inputs unsharded; the VLM shards them after building their positions.
    if config.vlm is not None and not hasattr(model.model, "cp_context"):
        raise ValueError(f"{type(model).__name__} does not shard multimodal inputs for context parallelism; set cp=1")
    cp_group = parallel_dims.world_mesh["cp"].get_group()
    cp_rank = parallel_dims.world_mesh["cp"].get_local_rank()

    # Delayed import: ulysses_attn lives under trainer.models, which imports back into
    # prime_rl.utils — a top-level import would deadlock at startup.
    from prime_rl.trainer.models.layers.ulysses_attn import substitute_ulysses_attn

    substitute_ulysses_attn(cp_group, attn_impl=config.attn)

    if config.cp_balanced and not getattr(model, "supports_balanced_cp", False):
        raise ValueError(f"{type(model).__name__} does not support model.cp_balanced; set it to false")
    cp_context = CPContext(cp_group, cp_rank, parallel_dims.cp, balanced=config.cp_balanced)
    for module in model.modules():
        if not hasattr(module, "cp_context"):
            continue
        if not isinstance(module.cp_context, CPContext):
            raise TypeError(
                f"{type(module).__name__}.cp_context is {type(module.cp_context).__name__}, not a CPContext; "
                "context-parallel setup claims that attribute name, so rename it"
            )
        module.cp_context = cp_context

    get_logger().info(f"Configured context parallelism (cp={parallel_dims.cp})")


def cp_chunk_spans(total: int, cp_rank: int, cp_world_size: int, balanced: bool = False) -> list[tuple[int, int]]:
    """The `[start, end)` token ranges of a `total`-token row that `cp_rank` holds, in the order it holds them.

    Contiguous: the rank's one chunk of `cp_world_size`. Balanced: the row is cut into `2 * cp_world_size`
    chunks and rank `r` holds chunks `r` and `2 * cp_world_size - 1 - r`, an early one and a late one, so
    under causal attention every rank's queries read the same number of keys in total.
    """
    if not balanced or cp_world_size == 1:
        size = total // cp_world_size
        return [(cp_rank * size, (cp_rank + 1) * size)]
    size = total // (2 * cp_world_size)
    late = 2 * cp_world_size - 1 - cp_rank
    return [(cp_rank * size, (cp_rank + 1) * size), (late * size, (late + 1) * size)]


def cp_token_positions(
    total: int, cp_rank: int, cp_world_size: int, balanced: bool, device: torch.device
) -> torch.Tensor:
    """`(total // cp_world_size,)` int64: the row position of each token this rank holds, in its local order."""
    return torch.cat(
        [torch.arange(a, b, device=device) for a, b in cp_chunk_spans(total, cp_rank, cp_world_size, balanced)]
    )


def cp_sequence_order(total: int, cp_world_size: int, balanced: bool, device: torch.device) -> torch.Tensor | None:
    """Index that puts a tensor all-gathered over CP (rank-major, each rank in its local order) back in row order.

    `gathered[order]` is in row order. None for the contiguous layout, where the gather already is.
    """
    if not balanced or cp_world_size == 1:
        return None
    gathered = torch.cat([cp_token_positions(total, r, cp_world_size, True, device) for r in range(cp_world_size)])
    return torch.argsort(gathered)


def shard_for_cp(
    t: torch.Tensor, cp_rank: int, cp_world_size: int, seq_dim: int = 1, balanced: bool = False
) -> torch.Tensor:
    """
    Shard a tensor for context parallelism.
    Args:
        t: The tensor to shard.
        cp_rank: The rank of the current process.
        cp_world_size: The number of processes in the context parallel group.
        balanced: Take the rank's two chunks of the balanced layout (`cp_chunk_spans`).
    Returns:
        The shard of the tensor for the current rank.
    """

    if seq_dim == 1 and t.shape[0] != 1:
        raise ValueError(f"For CP, tensor must have batch dimension 1, got shape={tuple(t.shape)}")
    if t.shape[seq_dim] % cp_world_size != 0:
        raise ValueError(
            f"CP requires sequence dimension {seq_dim} to be divisible by cp size: "
            f"shape={tuple(t.shape)}, cp_size={cp_world_size}; "
            "uneven shards deadlock CP collectives (e.g. ulysses all-to-all)"
        )

    if balanced and cp_world_size > 1:
        if t.shape[seq_dim] % (2 * cp_world_size) != 0:
            raise ValueError(
                f"Balanced CP requires sequence dimension {seq_dim} to be divisible by 2 * cp size: "
                f"shape={tuple(t.shape)}, cp_size={cp_world_size}"
            )
        chunks = torch.chunk(t, 2 * cp_world_size, dim=seq_dim)
        return torch.cat([chunks[cp_rank], chunks[2 * cp_world_size - 1 - cp_rank]], dim=seq_dim)

    chunked_t = torch.chunk(t, cp_world_size, dim=seq_dim)

    # Clone: a slice is a view, and torch.compile compiles a layer that receives a view separately from one
    # that receives a non-view. Later decoder layers receive non-views, so returning a view would compile the
    # first layer twice.
    return chunked_t[cp_rank].clone()


def shard_position_ids_for_cp(
    position_ids: torch.Tensor, cp_rank: int, cp_world_size: int, balanced: bool = False
) -> torch.Tensor:
    seq_dim = 2 if position_ids.ndim == 3 else 1
    return shard_for_cp(position_ids, cp_rank=cp_rank, cp_world_size=cp_world_size, seq_dim=seq_dim, balanced=balanced)


def gather_for_cp(t: torch.Tensor, cp_group: dist.ProcessGroup) -> torch.Tensor:
    return all_gather(t, 1, cp_group)


def gather_ragged_for_cp(t: torch.Tensor, sizes: list[int], cp_group: dist.ProcessGroup) -> torch.Tensor:
    """All-gather (with grad) a flat tensor whose length differs per CP rank, ``sizes`` holding every rank's."""
    padded = torch.nn.functional.pad(t, (0, max(sizes) - t.shape[0]))
    gathered = all_gather(padded, 0, cp_group).view(len(sizes), -1)
    return torch.cat([row[:size] for row, size in zip(gathered, sizes, strict=True)])


def gather_for_cp_wo_grad(t: torch.Tensor, cp_world_size: int, cp_group: dist.ProcessGroup) -> torch.Tensor:
    empty_like_t = [torch.empty_like(t) for _ in range(cp_world_size)]
    dist.all_gather(empty_like_t, t, group=cp_group)
    return torch.cat(empty_like_t, dim=1)


def validate_cp_seq_lens(seq_lens: torch.Tensor, seq_len: int) -> None:
    """Attention builds full-sequence cu_seqlens from seq_lens; check on the CPU copy that they cover the sequence."""
    if int(seq_lens.sum()) != seq_len:
        raise ValueError(f"seq_lens sum must equal sequence length: {seq_lens.tolist()} vs {seq_len}")


def setup_cp_params(
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    cp_rank: int,
    cp_world_size: int,
    balanced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shard input_ids and position_ids along the sequence."""
    input_ids = shard_for_cp(input_ids, cp_rank=cp_rank, cp_world_size=cp_world_size, balanced=balanced)
    position_ids = shard_position_ids_for_cp(position_ids, cp_rank, cp_world_size, balanced=balanced)
    return input_ids, position_ids
