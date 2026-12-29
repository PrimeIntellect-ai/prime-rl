from dataclasses import replace
from functools import wraps


def slice_first(op_chain: tuple, shape: tuple) -> tuple:
    """The same view of a source of this ``shape``, but with the slices first and the steps that only reorder, add or
    remove dimensions behind them. Steps from the first one of another kind on stay as they are."""
    ranges = [(0, size) for size in shape]
    dims = list(range(len(shape)))  # The source dimension behind each dimension of the view, None for an added one
    moved, reordered = 0, False
    for name, args, kwargs in op_chain:
        if kwargs:
            break
        if name in ("transpose", "permute"):
            order = list(range(len(dims)))
            if name == "transpose":
                a, b = args
                order[a], order[b] = order[b], order[a]
            else:
                order = args[0] if isinstance(args[0], (tuple, list)) else args
            dims = [dims[dim] for dim in order]
            reordered = True
        elif name == "unsqueeze":
            dims.insert(args[0] % (len(dims) + 1), None)
            reordered = True
        elif name in ("narrow", "select", "__getitem__"):
            slices = _slices(name, args, [1 if dim is None else ranges[dim][1] for dim in dims])
            if slices is None or any(
                dim is None and keep and length != 1 for dim, (_, length, keep) in zip(dims, slices)
            ):
                break
            kept = []
            for dim, (start, length, keep) in zip(dims, slices):
                if dim is not None:
                    ranges[dim] = (ranges[dim][0] + start, length)
                if keep:
                    kept.append(dim)
            dims = kept
        else:
            break
        moved += 1
    if not reordered:
        return op_chain

    narrows = [("narrow", (dim, *ranges[dim]), ()) for dim, size in enumerate(shape) if ranges[dim] != (0, size)]
    left = [dim for dim in range(len(shape)) if dim in dims]
    selects = [("select", (dim, 0), ()) for dim in reversed(range(len(shape))) if dim not in dims]
    order = tuple(left.index(dim) for dim in dims if dim is not None)
    permutes = [("permute", (order,), ())] if order != tuple(range(len(order))) else []
    unsqueezes = [("unsqueeze", (index,), ()) for index, dim in enumerate(dims) if dim is None]
    return (*narrows, *selects, *permutes, *unsqueezes, *op_chain[moved:])


def _slices(name: str, args: tuple, sizes: list[int]) -> list[tuple[int, int, bool]] | None:
    """The start and length that a step takes of each dimension, and whether it keeps the dimension. None if the step
    is not a plain slice."""
    slices = [(0, size, True) for size in sizes]
    if name == "narrow":
        dim, start, length = args
        slices[dim] = (start % sizes[dim] if start < 0 else start, length, True)
        return slices
    if name == "select":
        dim, index = args
        slices[dim] = (index % sizes[dim], 1, False)
        return slices
    indices = args[0] if isinstance(args[0], tuple) else (args[0],)
    for dim, index in enumerate(indices):
        if type(index) is int:
            slices[dim] = (index % sizes[dim], 1, False)
        elif isinstance(index, slice) and index.step in (None, 1):
            start, stop, _ = index.indices(sizes[dim])
            slices[dim] = (start, max(stop - start, 0), True)
        else:
            return None
    return slices


def patch_slice_reads() -> None:
    """INTERIM workaround for ModelExpress; remove once its planner finds the slice of a reordered source.

    To read a slice, ModelExpress searches the recorded steps, in order, for the smallest part of the source that holds
    it in few pieces. A step that adds a dimension ends that search, and one that transposes splits every later part
    into many pieces. The conversions of Inkling 2 and gpt-oss take these steps before the loader picks its experts, so
    an engine would read all experts of the layer for each slice it needs.
    """
    from modelexpress_rl.refit.reshard import transfer_plan

    original = transfer_plan._plan_local_replay
    if getattr(original, "_prime_rl_slices_first", False):
        return

    @wraps(original)
    def plan_local_replay(copy, source, *args, **kwargs):
        op_chain = slice_first(copy.op_chain, tuple(source.global_shape))
        return original(replace(copy, op_chain=op_chain), source, *args, **kwargs)

    plan_local_replay._prime_rl_slices_first = True
    transfer_plan._plan_local_replay = plan_local_replay
