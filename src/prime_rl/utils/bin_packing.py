"""Bin packing."""

import bisect

import numpy as np


def fill_rows(
    lengths: list[int] | np.ndarray, num_rows: int, capacity: int, whole: np.ndarray | None = None
) -> np.ndarray:
    """Items of ``num_rows * capacity`` tokens in all, none longer than ``capacity``, in ``num_rows`` full rows of
    ``capacity``: longest first, each into the fullest row with room for it (best fit decreasing; Ding et al., 2024),
    then the items that fit nowhere cut to fill the gaps, the largest gap first. Returns the pieces row by row, in the
    order placed: the row, the item, the offset in it and the length. Rows are found by their free space, which has at
    most ``capacity`` values.

    Items marked ``whole`` are never cut: they go first, in their order. Beside other items, which fill around them,
    each goes into the emptiest row, so that they (and the work they bring, such as images) spread evenly over the
    rows; alone, each goes into the fullest row with room. One that fits in no row raises (`whole_misfit` finds it
    beforehand). With fewer tokens than the rows hold, the rows keep the space left."""
    lengths = np.asarray(lengths, dtype=np.int64)
    whole = np.zeros(len(lengths), dtype=bool) if whole is None else np.asarray(whole, dtype=bool)
    by_space = {capacity: list(range(num_rows))[::-1]}  # free space -> the rows with that much free space
    spaces = [capacity]  # the keys of by_space, sorted

    def take(k: int) -> tuple[int, int]:
        space = spaces[k]
        row = by_space[space].pop()
        if not by_space[space]:
            del by_space[space], spaces[k]
        return row, space

    def give(row: int, space: int) -> None:
        if space:
            if space not in by_space:
                by_space[space] = []
                bisect.insort(spaces, space)
            by_space[space].append(row)

    spread = whole.any() and not whole.all()
    order = np.argsort(-lengths, kind="stable")
    order = np.concatenate([np.flatnonzero(whole), order[~whole[order]]])
    rows, left = [], []  # the row of every item in order, -1 if it fits nowhere
    for item, size, keep in zip(order.tolist(), lengths[order].tolist(), whole[order].tolist()):
        k = len(spaces) - 1 if keep and spread and spaces[-1] >= size else bisect.bisect_left(spaces, size)
        if k == len(spaces):
            if keep:
                raise ValueError(f"A whole item of {size} tokens fits in no row")
            rows.append(-1)
            left.append(item)
            continue
        row, space = take(k)
        rows.append(row)
        give(row, space - size)
    cuts = []
    for item in left:
        offset, size = 0, int(lengths[item])
        while offset < size:
            row, space = take(len(spaces) - 1)
            length = min(space, size - offset)
            cuts.append((row, item, offset, length))
            give(row, space - length)
            offset += length
    rows = np.array(rows, dtype=np.int64)
    placed = order[rows >= 0]
    pieces = np.concatenate(
        [
            np.stack([rows[rows >= 0], placed, np.zeros_like(placed), lengths[placed]], axis=1),
            np.array(cuts, dtype=np.int64).reshape(-1, 4),
        ]
    )
    return pieces[np.argsort(pieces[:, 0], kind="stable")]


def whole_misfit(lengths: list[int] | np.ndarray, num_rows: int, capacity: int, spread: bool = False) -> int:
    """The first of the whole items ``lengths`` that fits in no row when `fill_rows` places them in their order into
    ``num_rows`` empty rows of ``capacity`` (into the emptiest row when ``spread``, beside other items; else into the
    fullest with room), or ``len(lengths)`` if all fit."""
    spaces = [capacity] * num_rows  # every row's free space, sorted
    for index, size in enumerate(np.asarray(lengths).tolist()):
        k = len(spaces) - 1 if spread and spaces[-1] >= size else bisect.bisect_left(spaces, size)
        if k == len(spaces):
            return index
        bisect.insort(spaces, spaces.pop(k) - size)
    return len(lengths)
