"""Autograd and compile-friendly distributed collectives."""

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup


@torch.library.custom_op("prime_rl_collectives::all_to_all_single", mutates_args=())
def _all_to_all_single(
    x: torch.Tensor,
    output_splits: torch.Tensor,
    input_splits: torch.Tensor,
    group_name: str,
    output_size: int,
) -> torch.Tensor:
    output_split_list = output_splits.tolist()
    input_split_list = input_splits.tolist()
    output = x.new_empty((output_size, *x.shape[1:]))
    dist.all_to_all_single(
        output,
        x.contiguous(),
        output_split_list,
        input_split_list,
        group=dist.distributed_c10d._resolve_process_group(group_name),
    )
    return output


@_all_to_all_single.register_fake
def _all_to_all_single_fake(
    x: torch.Tensor,
    output_splits: torch.Tensor,
    input_splits: torch.Tensor,
    group_name: str,
    output_size: int,
) -> torch.Tensor:
    return x.new_empty((output_size, *x.shape[1:]))


def _all_to_all_setup_context(ctx, inputs, output) -> None:
    x, output_splits, input_splits, group_name, _ = inputs
    ctx.save_for_backward(output_splits, input_splits)
    ctx.group_name = group_name
    ctx.input_size = x.shape[0]


def _all_to_all_backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
    output_splits, input_splits = ctx.saved_tensors
    return (
        _all_to_all_single(
            grad_output,
            input_splits,
            output_splits,
            ctx.group_name,
            ctx.input_size,
        ),
        None,
        None,
        None,
        None,
    )


_all_to_all_single.register_autograd(_all_to_all_backward, setup_context=_all_to_all_setup_context)


def _equal_split_all_to_all(x: torch.Tensor, group_name: str) -> torch.Tensor:
    output = x.new_empty(x.shape)
    dist.all_to_all_single(
        output,
        x.contiguous(),
        group=dist.distributed_c10d._resolve_process_group(group_name),
    )
    return output


@torch.library.custom_op("prime_rl_collectives::all_to_all_single_equal", mutates_args=())
def _all_to_all_single_equal(x: torch.Tensor, group_name: str) -> torch.Tensor:
    return _equal_split_all_to_all(x, group_name)


@_all_to_all_single_equal.register_fake
def _all_to_all_single_equal_fake(x: torch.Tensor, group_name: str) -> torch.Tensor:
    return x.new_empty(x.shape)


def _all_to_all_equal_backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
    return _all_to_all_single_equal(grad_output, ctx.group_name), None


def _all_to_all_equal_setup_context(ctx, inputs, output) -> None:
    _, group_name = inputs
    ctx.group_name = group_name


_all_to_all_single_equal.register_autograd(
    _all_to_all_equal_backward,
    setup_context=_all_to_all_equal_setup_context,
)


@torch.library.custom_op("prime_rl_collectives::all_to_all_counts", mutates_args=())
def _all_to_all_counts(counts: torch.Tensor, group_name: str) -> torch.Tensor:
    """Equal-split all-to-all of integer counts, a separate op so activation checkpointing can save its output."""
    return _equal_split_all_to_all(counts, group_name)


@_all_to_all_counts.register_fake
def _all_to_all_counts_fake(counts: torch.Tensor, group_name: str) -> torch.Tensor:
    return counts.new_empty(counts.shape)


@torch.library.custom_op("prime_rl_collectives::mxfp8_all_to_all", mutates_args=())
def _mxfp8_all_to_all(
    x: torch.Tensor,
    output_splits: torch.Tensor,
    input_splits: torch.Tensor,
    group_name: str,
    quantized: bool,
    output_size: int,
) -> torch.Tensor:
    # Deferred: prime-kernels is the optional `kernels` extra, and this module is imported by
    # every trainer run, not just MXFP8 ones.
    import prime_kernels

    kernel = prime_kernels.load("mxfp8_moe")
    operation = kernel.all_to_all_dispatch if quantized else kernel.all_to_all_combine
    return operation(
        x,
        output_splits.tolist(),
        input_splits.tolist(),
        dist.distributed_c10d._resolve_process_group(group_name),
    )


@_mxfp8_all_to_all.register_fake
def _mxfp8_all_to_all_fake(
    x: torch.Tensor,
    output_splits: torch.Tensor,
    input_splits: torch.Tensor,
    group_name: str,
    quantized: bool,
    output_size: int,
) -> torch.Tensor:
    return x.new_empty((output_size, *x.shape[1:]))


def _mxfp8_all_to_all_setup_context(ctx, inputs, output) -> None:
    x, output_splits, input_splits, group_name, quantized, _ = inputs
    ctx.save_for_backward(output_splits, input_splits)
    ctx.group_name = group_name
    ctx.quantized = quantized
    ctx.input_size = x.shape[0]


def _mxfp8_all_to_all_backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None, None]:
    output_splits, input_splits = ctx.saved_tensors
    return (
        _mxfp8_all_to_all(
            grad_output,
            input_splits,
            output_splits,
            ctx.group_name,
            not ctx.quantized,
            ctx.input_size,
        ),
        None,
        None,
        None,
        None,
        None,
    )


_mxfp8_all_to_all.register_autograd(
    _mxfp8_all_to_all_backward,
    setup_context=_mxfp8_all_to_all_setup_context,
)


@torch.library.custom_op("prime_rl_collectives::all_gather", mutates_args=())
def _all_gather(x: torch.Tensor, dim: int, group_size: int, group_name: str) -> torch.Tensor:
    gathered = x.movedim(dim, 0).contiguous()
    output = gathered.new_empty((gathered.shape[0] * group_size, *gathered.shape[1:]))
    dist.all_gather_into_tensor(
        output,
        gathered,
        group=dist.distributed_c10d._resolve_process_group(group_name),
    )
    return output.movedim(0, dim).contiguous()


@_all_gather.register_fake
def _all_gather_fake(x: torch.Tensor, dim: int, group_size: int, group_name: str) -> torch.Tensor:
    shape = list(x.shape)
    shape[dim] *= group_size
    return x.new_empty(shape)


@torch.library.custom_op("prime_rl_collectives::reduce_scatter_sum", mutates_args=())
def _reduce_scatter_sum(x: torch.Tensor, dim: int, group_size: int, group_name: str) -> torch.Tensor:
    scattered = x.movedim(dim, 0).contiguous()
    output = scattered.new_empty((scattered.shape[0] // group_size, *scattered.shape[1:]))
    dist.reduce_scatter_tensor(
        output,
        scattered,
        group=dist.distributed_c10d._resolve_process_group(group_name),
    )
    return output.movedim(0, dim).contiguous()


@_reduce_scatter_sum.register_fake
def _reduce_scatter_sum_fake(x: torch.Tensor, dim: int, group_size: int, group_name: str) -> torch.Tensor:
    shape = list(x.shape)
    shape[dim] //= group_size
    return x.new_empty(shape)


def _collective_setup_context(ctx, inputs, output) -> None:
    _, dim, group_size, group_name = inputs
    ctx.dim = dim
    ctx.group_size = group_size
    ctx.group_name = group_name


def _all_gather_backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
    return (
        _reduce_scatter_sum(grad_output, ctx.dim, ctx.group_size, ctx.group_name),
        None,
        None,
        None,
    )


def _reduce_scatter_backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
    return (
        _all_gather(grad_output, ctx.dim, ctx.group_size, ctx.group_name),
        None,
        None,
        None,
    )


_all_gather.register_autograd(_all_gather_backward, setup_context=_collective_setup_context)
_reduce_scatter_sum.register_autograd(_reduce_scatter_backward, setup_context=_collective_setup_context)


def _cp_left_halo_splits(
    cp_rank: int,
    cp_world_size: int,
    seq_len_local: int,
    halo_size: int,
) -> tuple[list[int], list[int], list[tuple[int, int]]]:
    """Compute ``(send_splits, recv_splits, send_slices)`` for a CP left-halo exchange."""
    my_start = cp_rank * seq_len_local
    my_end = my_start + seq_len_local
    send_splits = [0] * cp_world_size
    recv_splits = [0] * cp_world_size
    send_slices: list[tuple[int, int]] = []

    for dst in range(cp_world_size):
        dst_need_lo = dst * seq_len_local - halo_size
        dst_need_hi = dst * seq_len_local
        lo = max(my_start, dst_need_lo)
        hi = min(my_end, dst_need_hi)
        if hi > lo:
            send_splits[dst] = hi - lo
            send_slices.append((lo - my_start, hi - my_start))

    need_lo = my_start - halo_size
    need_hi = my_start
    for src in range(cp_world_size):
        src_start = src * seq_len_local
        src_end = src_start + seq_len_local
        lo = max(src_start, need_lo)
        hi = min(src_end, need_hi)
        if hi > lo:
            recv_splits[src] = hi - lo

    return send_splits, recv_splits, send_slices


@torch.library.custom_op("prime_rl_collectives::cp_left_halo_forward", mutates_args=())
def _cp_left_halo_forward(
    x: torch.Tensor,
    halo_size: int,
    cp_rank: int,
    cp_world_size: int,
    group_name: str,
) -> torch.Tensor:
    bsz, seq_len_local, channels = x.shape
    send_splits, recv_splits, send_slices = _cp_left_halo_splits(
        cp_rank, cp_world_size, seq_len_local, halo_size
    )
    if send_slices:
        send_buf = torch.cat([x[:, lo:hi, :] for lo, hi in send_slices], dim=1).transpose(0, 1).contiguous()
    else:
        send_buf = x.new_empty((0, bsz, channels))

    total_recv = sum(recv_splits)
    recv_buf = x.new_empty((total_recv, bsz, channels))
    dist.all_to_all_single(
        recv_buf,
        send_buf,
        recv_splits,
        send_splits,
        group=dist.distributed_c10d._resolve_process_group(group_name),
    )

    out = x.new_zeros((bsz, halo_size, channels))
    if total_recv > 0:
        pad_left = halo_size - total_recv
        out[:, pad_left:halo_size, :] = recv_buf.transpose(0, 1)
    return out


@_cp_left_halo_forward.register_fake
def _cp_left_halo_forward_fake(
    x: torch.Tensor,
    halo_size: int,
    cp_rank: int,
    cp_world_size: int,
    group_name: str,
) -> torch.Tensor:
    bsz, _, channels = x.shape
    return x.new_empty((bsz, halo_size, channels))


@torch.library.custom_op("prime_rl_collectives::cp_left_halo_backward", mutates_args=())
def _cp_left_halo_backward_op(
    grad_halo: torch.Tensor,
    seq_len_local: int,
    halo_size: int,
    cp_rank: int,
    cp_world_size: int,
    group_name: str,
) -> torch.Tensor:
    bsz, _, channels = grad_halo.shape
    send_splits, recv_splits, send_slices = _cp_left_halo_splits(
        cp_rank, cp_world_size, seq_len_local, halo_size
    )
    total_recv_fwd = sum(recv_splits)
    if total_recv_fwd > 0:
        pad_left = halo_size - total_recv_fwd
        grad_send = grad_halo[:, pad_left:halo_size, :].transpose(0, 1).contiguous()
    else:
        grad_send = grad_halo.new_empty((0, bsz, channels))

    total_send_fwd = sum(send_splits)
    grad_recv = grad_halo.new_empty((total_send_fwd, bsz, channels))
    dist.all_to_all_single(
        grad_recv,
        grad_send,
        send_splits,
        recv_splits,
        group=dist.distributed_c10d._resolve_process_group(group_name),
    )

    grad_x = grad_halo.new_zeros((bsz, seq_len_local, channels))
    if total_send_fwd > 0:
        grad_recv_bs = grad_recv.transpose(0, 1)
        offset = 0
        for lo, hi in send_slices:
            length = hi - lo
            grad_x[:, lo:hi, :] = grad_x[:, lo:hi, :] + grad_recv_bs[:, offset : offset + length, :]
            offset += length
    return grad_x


@_cp_left_halo_backward_op.register_fake
def _cp_left_halo_backward_op_fake(
    grad_halo: torch.Tensor,
    seq_len_local: int,
    halo_size: int,
    cp_rank: int,
    cp_world_size: int,
    group_name: str,
) -> torch.Tensor:
    bsz, _, channels = grad_halo.shape
    return grad_halo.new_empty((bsz, seq_len_local, channels))


def _cp_left_halo_setup_context(ctx, inputs, output) -> None:
    x, halo_size, cp_rank, cp_world_size, group_name = inputs
    ctx.seq_len_local = x.shape[1]
    ctx.halo_size = halo_size
    ctx.cp_rank = cp_rank
    ctx.cp_world_size = cp_world_size
    ctx.group_name = group_name


def _cp_left_halo_backward(ctx, grad_halo: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
    return (
        _cp_left_halo_backward_op(
            grad_halo,
            ctx.seq_len_local,
            ctx.halo_size,
            ctx.cp_rank,
            ctx.cp_world_size,
            ctx.group_name,
        ),
        None,
        None,
        None,
        None,
    )


_cp_left_halo_forward.register_autograd(_cp_left_halo_backward, setup_context=_cp_left_halo_setup_context)


def all_to_all_single(
    x: torch.Tensor,
    output_splits: torch.Tensor,
    input_splits: torch.Tensor,
    group: ProcessGroup,
    output_size: int,
) -> torch.Tensor:
    return _all_to_all_single(x, output_splits, input_splits, group.group_name, output_size)


def all_to_all_single_equal(x: torch.Tensor, group: ProcessGroup) -> torch.Tensor:
    return _all_to_all_single_equal(x, group.group_name)


def all_to_all_counts(counts: torch.Tensor, group: ProcessGroup) -> torch.Tensor:
    return _all_to_all_counts(counts, group.group_name)


def mxfp8_all_to_all_dispatch(
    x: torch.Tensor,
    output_splits: torch.Tensor,
    input_splits: torch.Tensor,
    group: ProcessGroup,
    output_size: int,
) -> torch.Tensor:
    return _mxfp8_all_to_all(x, output_splits, input_splits, group.group_name, True, output_size)


def mxfp8_all_to_all_combine(
    x: torch.Tensor,
    output_splits: torch.Tensor,
    input_splits: torch.Tensor,
    group: ProcessGroup,
    output_size: int,
) -> torch.Tensor:
    return _mxfp8_all_to_all(x, output_splits, input_splits, group.group_name, False, output_size)


def all_gather(x: torch.Tensor, dim: int, group: ProcessGroup) -> torch.Tensor:
    return _all_gather(x, dim, group.size(), group.group_name)


def cp_prepend_left_halo(
    x: torch.Tensor,
    halo_size: int,
    cp_group: ProcessGroup,
    cp_rank: int,
    cp_world_size: int,
) -> torch.Tensor:
    """Prepend the ``halo_size`` left-neighbor tokens across CP shards to ``x`` (``[B, S_local, C]``)."""
    if halo_size <= 0 or cp_world_size <= 1:
        return x
    halo = _cp_left_halo_forward(x, halo_size, cp_rank, cp_world_size, cp_group.group_name)
    return torch.cat([halo, x], dim=1)


__all__ = [
    "all_gather",
    "all_to_all_counts",
    "all_to_all_single",
    "all_to_all_single_equal",
    "cp_prepend_left_halo",
    "mxfp8_all_to_all_combine",
    "mxfp8_all_to_all_dispatch",
]
