from collections import Counter
from itertools import chain, product, repeat

from prime_rl.dashboard.branches import BranchPaths
from prime_rl.monitors.file.traces.update import branch_node_paths


def test_leaf_order_cycles_and_first_credit_match_writer():
    # Includes forests, forward references, non-root cycles and leaves
    # entering the same cycle at different positions.
    for parents in product([None, -1, 0, 1, 2, 3, 4], repeat=4):
        expected = branch_node_paths([{"parent": p} for p in parents])
        paths = BranchPaths(parents)
        assert len(paths) == len(expected)
        counts = Counter(i for path in expected for i in path)
        assert paths.shared() == {i for i, n in counts.items() if n > 1}
        seen, credited = set(), set()
        for k in reversed(range(len(paths))):
            assert paths.path(k) == expected[k]
            assert paths.path(k, seen) == [i for i in expected[k] if i not in credited]
            credited.update(expected[k])
            assert seen == credited
        assert paths.union([-1, 0, 2, 5]) == {i for path in expected[::2] for i in path}


def test_large_fork_credits_each_node_once():
    prefix = 8192
    paths = BranchPaths(chain(range(-1, prefix - 1), repeat(prefix - 1, prefix)))
    assert len(paths) == prefix
    assert paths.shared() == set(range(prefix))
    assert paths.union(range(prefix)) == set(range(2 * prefix))
    seen = set()
    assert paths.path(0, seen) == list(range(prefix + 1))
    for i in range(1, prefix):
        assert paths.path(i, seen) == [prefix + i]


def test_branch_timing_matches_path_extrema():
    # Exercise every parent graph on four nodes, including cycles
    # entered from multiple leaves. A call can have an end but no start.
    for parents in product([None, 0, 1, 2, 3], repeat=4):
        paths = BranchPaths(parents)
        nodes = [{"parent": p, "timestamp": t} for p, t in zip(parents, [10, None, 1, None], strict=True)]
        calls = {
            0: [{"started_at": 3, "ended_at": 4, "status": "completed"}],
            1: [{"started_at": None, "ended_at": 8, "status": "completed"}],
            2: [{"started_at": 0, "ended_at": None, "status": "running"}],
        }
        for completed in (False, True):
            result = paths.timeline(nodes, calls, paths.shared(), completed)
            expected = []
            for i, path in enumerate(branch_node_paths(nodes)):
                stamps = [nodes[j]["timestamp"] for j in path if nodes[j]["timestamp"] is not None]
                spans = [span for j in path for span in calls.get(j, [])]
                starts = [span["started_at"] for span in spans if span["started_at"] is not None]
                ends = [span["ended_at"] for span in spans if span["ended_at"] is not None]
                unique = set(path) - paths.shared()
                own = [s["started_at"] for j in unique for s in calls.get(j, []) if s["started_at"] is not None]
                unique_stamps = [nodes[j]["timestamp"] for j in unique if nodes[j]["timestamp"] is not None]
                start = min(starts or stamps, default=None)
                done = completed or (start is None and all(span["status"] == "completed" for span in spans))
                expected.append(
                    (
                        min(own or unique_stamps or starts or stamps, default=float("inf")),
                        i,
                        path[-1],
                        start,
                        min(ends, default=None),
                        max(ends + stamps, default=None) if done else None,
                        "completed" if done else "running",
                    )
                )
            assert result == sorted(expected)


def test_compact_timeline_does_not_duplicate_shared_calls():
    from prime_rl.dashboard.server import project_episode_timeline

    size = 1024
    nodes = [{"parent": i} for i in chain(range(-1, size - 1), repeat(size - 1, size))]
    calls = [{"node": i, "time": {"start": i, "end": i + 0.1}} for i in range(2 * size)]
    data = project_episode_timeline({"traces": [{"nodes": nodes, "calls": calls, "is_completed": True}]}, compact=True)
    assert len(data["lanes"]) == size + 1
    records = data["trees"][0]["calls"]
    assert len(records) == 2 * size
    assert sum(span["shared"] for span in records) == size
    assert sum(len(row["spans"]) for row in data["lanes"][1:]) == size
    assert data["lanes"][-1]["ended_at"] == 2 * size - 0.9
