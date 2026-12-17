"""Index physical trace branches in monitor (leaf) order without copying paths."""

from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass
from math import inf
from typing import NamedTuple


class BranchFrame(NamedTuple):
    sort_start: float
    index: int
    leaf: int
    start: float | None
    first_end: float | None
    end: float | None
    status: str


class BranchPaths:
    """Match the writer's branch_node_paths, including torn or cyclic trees.

    Only materialize the requested path. With a shared visited set, a batch
    of walks touches every credited node once, even across a large fork.
    """

    def __init__(self, parents: Iterable[int | None]):
        raw = list(parents)
        n = len(raw)
        self.parents = [p if isinstance(p, int) and 0 <= p < n else -1 for p in raw]
        self.children = bytearray(n)
        for p in self.parents:
            if p >= 0 and self.children[p] < 2:
                self.children[p] += 1
        self.leaves = [i for i, count in enumerate(self.children) if not count]

    def __len__(self) -> int:
        return len(self.leaves)

    def path(self, branch: int, seen: set[int] | None = None) -> list[int]:
        """Stop at a previously visited prefix or a cycle."""
        if seen is None:
            seen = set()
        path = []
        i = self.leaves[branch]
        while i >= 0 and i not in seen:
            seen.add(i)
            path.append(i)
            i = self.parents[i]
        path.reverse()
        return path

    def union(self, branches: Iterable[int]) -> set[int]:
        seen = set()
        for branch in branches:
            if 0 <= branch < len(self):
                self.path(branch, seen)
        return seen

    def shared(self) -> set[int]:
        # On the second visit by a different leaf all ancestors become
        # shared too. No walk has to go past an already shared node.
        first = [-1] * len(self.parents)
        shared = set()
        for leaf in self.leaves:
            i = leaf
            while i >= 0 and i not in shared and first[i] != leaf:
                if first[i] != -1:
                    shared.add(i)
                first[i] = leaf
                i = self.parents[i]
        return shared

    def timeline(self, nodes: list[dict], by_node: dict, shared: set[int], completed: bool) -> list[BranchFrame]:
        """Compute branch bounds once per node. Reuse the prefix at a fork.

        Branch labels follow leaf order. Layout prefers the earliest call
        unique to a branch, then its unique timestamps, then the full path.
        """
        seen = set()
        prefixes = {}
        frames = []
        for branch, leaf in enumerate(self.leaves):
            suffix = self.path(branch, seen)
            ancestor = self.parents[suffix[0]]
            # A previously visited ancestor necessarily has two or more
            # children. Only these junctions need a saved prefix.
            times = copy(prefixes[ancestor]) if ancestor in prefixes else _Times()
            for j, i in enumerate(suffix):
                times.extend(nodes[i].get("timestamp"), by_node.get(i, ()), i in shared)
                if self.children[i] >= 2 and i in shared:
                    prefixes[i] = copy(times)
                    if i == ancestor:
                        # A cycle is visited once per path, entering from
                        # any member. Its extrema are independent of order.
                        for member in suffix[:j]:
                            if self.children[member] >= 2:
                                prefixes[member] = prefixes[i]
            start = times.call if times.call != inf else times.stamp
            sort = times.own_call if times.own_call != inf else times.own_stamp
            done = completed or (start == inf and not times.running)
            frames.append(
                BranchFrame(
                    sort if sort != inf else start,
                    branch,
                    leaf,
                    start if start != inf else None,
                    times.first_end if times.first_end != inf else None,
                    times.end if done and times.end != -inf else None,
                    "completed" if done else "running",
                )
            )
        frames.sort()
        return frames


@dataclass(slots=True)
class _Times:
    call: float = inf
    stamp: float = inf
    own_call: float = inf
    own_stamp: float = inf
    first_end: float = inf
    end: float = -inf
    running: bool = False

    def extend(self, stamp: float | None, spans: Iterable[dict], shared: bool) -> None:
        if stamp is not None:
            self.stamp = min(self.stamp, stamp)
            self.end = max(self.end, stamp)
            if not shared:
                self.own_stamp = min(self.own_stamp, stamp)
        for span in spans:
            if (start := span["started_at"]) is not None:
                self.call = min(self.call, start)
                if not shared:
                    self.own_call = min(self.own_call, start)
            if (end := span["ended_at"]) is not None:
                self.first_end = min(self.first_end, end)
                self.end = max(self.end, end)
            if span["status"] == "running":
                self.running = True
