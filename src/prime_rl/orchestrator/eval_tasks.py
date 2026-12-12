import random
from array import array

import verifiers.v1 as vf


def shuffled_positions(count: int, select: vf.SelectConfig) -> array:
    """Use the same permutation as Taskset.shuffle, retaining original task indices."""
    order = array("I" if count <= 1 << 32 else "Q", range(count))
    random.Random(select.seed).shuffle(order)
    stop = select.skip + select.limit if select.limit is not None else None
    return order[select.skip : stop]


def load_eval_tasks(taskset: vf.Taskset, select: vf.SelectConfig, name: str) -> list[vf.Task]:
    """Load a fixed selection once for all epochs."""
    view = taskset.select(select)
    if not view.bounded:
        raise ValueError(f"Eval env {name} has an infinite taskset — set select.limit to bound it")

    if (
        not select.shuffle
        or (not select.skip and select.limit is None)
        or not select.include.empty
        or not select.exclude.empty
        or taskset.transform is not None
        or type(taskset).__iter__ is not vf.Taskset.__iter__
        or type(taskset).select is not vf.Taskset.select
    ):
        return list(view)

    # The default view clones each row to set its idx and system prompt.
    # For an eager list, shuffle positions first and clone only the slice.
    raw = view.load()
    override = {} if view.system_prompt is None else {"system_prompt": view.system_prompt}
    if type(raw) in (list, tuple):
        return [raw[i].with_data(idx=i, **override) for i in shuffled_positions(len(raw), select)]

    # The loader can be single-use. Feed these rows to the original view transform.
    rows = (task.with_data(idx=i, **override) for i, task in enumerate(raw))
    assert view.transform is not None
    return list(view.transform(rows))
