"""Bin packing."""

import bisect

import numpy as np


def fill_rows(lengths: list[int] | np.ndarray, num_rows: int, capacity: int) -> np.ndarray:
    """Items of ``num_rows * capacity`` tokens in all, none longer than ``capacity``, in ``num_rows`` full rows of
    ``capacity``: longest first, each into the fullest row with room for it (best fit decreasing; Ding et al., 2024),
    then the items that fit nowhere cut to fill the gaps, the largest gap first. Returns the pieces row by row, in the
    order placed: the row, the item, the offset in it and the length. Rows are found by their free space, which has at
    most ``capacity`` values."""
    lengths = np.asarray(lengths, dtype=np.int64)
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

    order = np.argsort(-lengths, kind="stable")
    rows, left = [], []  # the row of every item in order, -1 if it fits nowhere
    ordered = lengths[order]
    # If many documents have the same length, place a run at a time. A row
    # getting fuller remains the best fit until the next item no longer fits.
    if len(order) >= 256 and ordered[-1] > 0 and np.count_nonzero(ordered[1:] != ordered[:-1]) < len(order) // 4:
        stops = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
        start = 0
        for end in [*stops.tolist(), len(order)]:
            size = int(ordered[start])
            while start < end:
                k = bisect.bisect_left(spaces, size)
                if k == len(spaces):
                    rows.extend([-1] * (end - start))
                    left.extend(order[start:end].tolist())
                    start = end
                    break
                row, space = take(k)
                count = min(space // size, end - start)
                rows.extend([row] * count)
                start += count
                give(row, space - count * size)
    else:
        # Consecutive short documents often go to the same row. Keep it out of the
        # sorted buckets until another row wins. On equal space it wins the bucket's LIFO tie.
        row, space = -1, 0
        for item, size in zip(order.tolist(), ordered.tolist()):
            k = bisect.bisect_left(spaces, size)
            if not space or space < size or (k < len(spaces) and spaces[k] < space):
                if k == len(spaces):
                    rows.append(-1)
                    left.append(item)
                    continue
                previous, remaining = row, space
                row, space = take(k)
                give(previous, remaining)
            rows.append(row)
            space -= size
        give(row, space)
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
    placed = rows >= 0
    whole = order[placed]
    n = len(whole)
    pieces = np.empty((n + len(cuts), 4), dtype=np.int64)
    pieces[:n, 0] = rows[placed]
    pieces[:n, 1] = whole
    pieces[:n, 2] = 0
    pieces[:n, 3] = lengths[whole]
    if cuts:
        pieces[n:] = cuts
    return pieces[np.argsort(pieces[:, 0], kind="stable")]
