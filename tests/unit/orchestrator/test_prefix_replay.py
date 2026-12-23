"""Unit tests for rollout prefix replay."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import verifiers.v1 as vf
from pydantic import ValidationError
from verifiers.v1.types import WeightVersionSpan

from prime_rl.configs.components.orchestrator import OrchestratorConfig
from prime_rl.configs.components.orchestrator.curriculum import (
    CurriculumConfig,
    DifficultyPoolSamplerConfig,
)
from prime_rl.configs.components.orchestrator.sources import (
    PrefixReplayTagConfig,
    TrainConfig,
    prefix_replay_tag_configs,
    prefix_replay_tag_ratios,
)
from prime_rl.env.fork import (
    FORK_DEPTH_KEY,
    FORK_POINTS_KEY,
    FORK_PREFIX_NODES_KEY,
    ForkPoint,
    emit_fork_point,
    extract_fork_points,
    mask_prefix_nodes,
)
from prime_rl.env.heads import EpisodeHead, TaskHead, TraceHead, _versions, trace_head
from prime_rl.orchestrator.prefix_replay import PrefixReplayPool
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.trajectories import UNVERSIONED, token_versions, trainable_token_layout
from prime_rl.utils.diff import diff_config


def _make_task(key: str) -> vf.Task:
    task = MagicMock(spec=vf.Task)
    task.key = key
    task.hash = f"hash-{key}"
    task.data = SimpleNamespace(idx=key)
    return task


def _make_episode(
    env_name: str,
    group_id: str,
    reward: float,
    fork_points: list[ForkPoint] | None = None,
    fork_depth: int = 0,
    ep_id: str = "ep-1",
) -> EpisodeHead:
    info: dict = {}
    if fork_points:
        info[FORK_POINTS_KEY] = [fp.model_dump(mode="json", exclude_none=True) for fp in fork_points]
    if fork_depth:
        info[FORK_DEPTH_KEY] = fork_depth
    trace = TraceHead(
        id=f"trace-{ep_id}",
        task=TaskHead(type="test", key="k"),
        reward=reward,
        ok=True,
        is_completed=True,
        num_turns=1,
        has_sampled_tokens=True,
        info=info,
    )
    return EpisodeHead(
        id=ep_id,
        env=vf.EnvInfo(name=env_name),
        task=TaskHead(type="test", key="k"),
        group=vf.GroupInfo(id=group_id),
        ok=True,
        traces=[trace],
    )


def _make_real_trace(num_nodes: int = 4, tokens_per_node: int = 3) -> vf.Trace:
    """Build a minimal real verifiers Trace with sampled nodes for loss-masking tests."""
    nodes: list[vf.MessageNode] = []
    for i in range(num_nodes):
        node = vf.MessageNode(
            parent=i - 1 if i > 0 else None,
            message={"role": "assistant" if i % 2 else "user", "content": f"msg-{i}"},
            token_ids=np.arange(tokens_per_node, dtype=np.int64),
            mask=np.ones(tokens_per_node, dtype=bool),
            logprobs=np.zeros(tokens_per_node, dtype=np.float32),
            sampled=True,
        )
        nodes.append(node)
    branch = vf.Branch(index=0, nodes=nodes, trainable=True)
    return vf.Trace(
        id="t1",
        task=vf.TraceTask(type="test", key="k1", data={}),
        agent=vf.AgentInfo(config={}),
        nodes=nodes,
        branches=[branch],
        ok=True,
        is_completed=True,
    )


# ── Config & inheritance tests ────────────────────────────────────────────────


def test_prefix_replay_config_defaults_validation_and_tags():
    assert prefix_replay_tag_ratios(0.0) == {}
    assert prefix_replay_tag_ratios({}) == {}
    assert prefix_replay_tag_ratios(0.25) == {None: 0.25}
    assert prefix_replay_tag_ratios({"post_compaction": 0.2, "end_of_rollout": 0.1}) == {
        "post_compaction": 0.2,
        "end_of_rollout": 0.1,
    }

    for bad in [-0.1, 1.1, True, {"": 0.2}, {"a": 0.6, "b": 0.5}, {"a": -0.1}, {"a": True}]:
        with pytest.raises(ValidationError):
            TrainConfig.model_validate({"prefix_replay": bad})

    orch = OrchestratorConfig(renderer={"name": "default"})
    assert orch.train.prefix_replay == 0.0


def test_train_config_inherits_and_overrides_prefix_replay_per_env():
    env = {"taskset": {"id": "harbor"}}

    train = TrainConfig.model_validate(
        {
            "prefix_replay": {"post_compaction": 0.2, "end_of_rollout": 0.1},
            "source": [
                {"name": "swe-env", "env": env},
                {
                    "name": "terminal-env",
                    "env": env,
                    "prefix_replay": {"post_compaction": 0.15},
                },
                {
                    "name": "math-env",
                    "env": env,
                    "prefix_replay": 0.0,
                },
            ],
        }
    )
    by_name = {s.resolved_name: s.prefix_replay for s in train.source}
    # swe-env inherits group defaults.
    assert by_name["swe-env"] == {"post_compaction": 0.2, "end_of_rollout": 0.1}
    # terminal-env overrides cleanly without leaking end_of_rollout from the group default.
    assert by_name["terminal-env"] == {"post_compaction": 0.15}
    # math-env disables prefix replay cleanly.
    assert by_name["math-env"] == 0.0

    # Live config diff allows changing per-env prefix_replay freely between float and tag dict.
    updated = TrainConfig.model_validate(
        {
            "prefix_replay": {"post_compaction": 0.2, "end_of_rollout": 0.1},
            "source": [
                {"name": "swe-env", "env": env},
                {
                    "name": "terminal-env",
                    "env": env,
                    "prefix_replay": {"post_compaction": 0.3},
                },
                {
                    "name": "math-env",
                    "env": env,
                    "prefix_replay": 0.1,
                },
            ],
        }
    )
    diff = diff_config(train, updated)
    assert diff.frozen == []
    assert len(diff.changes) == 2


# ── ForkPoint & loss masking tests ────────────────────────────────────────────


def test_emit_and_extract_fork_points():
    info: dict = {}
    fp = ForkPoint(
        tag="end_of_rollout",
        restore_path="/tmp/ckpt-1.restore",
        prefix_nodes=5,
        user_message="Are you sure? Check your work.",
    )
    emit_fork_point(info, fp)
    parsed = extract_fork_points(info)
    assert len(parsed) == 1
    assert parsed[0] == fp


def test_fork_point_all_snapshots_extracts_from_inline_restore():
    fp = ForkPoint(
        snapshot={"id": "s-direct"},
        restore={
            "episode_point": 1,
            "snapshots": [{"id": "s-ep"}, {"id": "s-direct"}],
            "checkpoints": [{"snapshots": {"workspace": {"id": "s-ckpt"}}}],
        },
    )
    assert {s["id"] for s in fp.all_snapshots()} == {"s-direct", "s-ep", "s-ckpt"}


def test_trace_head_preserves_fork_points_and_depth():
    trace = _make_real_trace(num_nodes=2, tokens_per_node=3)
    fp = ForkPoint(snapshot={"id": "snap-1"}, tag="post_compaction")
    emit_fork_point(trace, fp)
    trace.info[FORK_DEPTH_KEY] = 1

    head = trace_head(trace)
    assert extract_fork_points(head.info) == [fp]
    assert head.info[FORK_DEPTH_KEY] == 1


def test_mask_prefix_nodes_zeros_only_prefix_tokens_and_clears_weight_versions():
    trace = _make_real_trace(num_nodes=4, tokens_per_node=3)
    trace.nodes[0].weight_versions = [WeightVersionSpan(version="5", start=0, end=3)]
    trace.nodes[1].weight_versions = [WeightVersionSpan(version="5", start=0, end=3)]
    trace.nodes[2].weight_versions = [WeightVersionSpan(version="6", start=0, end=3)]
    trace.nodes[3].weight_versions = [WeightVersionSpan(version="6", start=0, end=3)]
    ep = vf.Episode(id="ep-1", task=vf.TraceTask(type="test", key="k1", data={}), traces=[trace], ok=True)

    assert trainable_token_layout(trace) == {0: [3, 3, 3, 3]}
    assert _versions(trace) == {5: 6, 6: 6}

    mask_prefix_nodes(ep, prefix_nodes=2)

    assert not np.any(trace.nodes[0].mask)
    assert not np.any(trace.nodes[1].mask)
    assert trace.nodes[0].sampled is False
    assert trace.nodes[1].sampled is False
    assert trace.nodes[0].weight_versions == []
    assert trace.nodes[1].weight_versions == []

    assert np.all(trace.nodes[2].mask)
    assert np.all(trace.nodes[3].mask)
    assert trace.nodes[2].sampled is True
    assert trace.nodes[3].sampled is True

    assert trainable_token_layout(trace) == {0: [3, 3]}
    assert _versions(trace) == {6: 6}
    assert list(token_versions(trace.branches[0])) == [UNVERSIONED] * 6 + [6] * 6


def test_mask_prefix_nodes_preserves_post_fork_subagent_traces():
    root_trace = _make_real_trace(num_nodes=2, tokens_per_node=2)
    root_trace.id = "root-1"
    sub_trace = _make_real_trace(num_nodes=1, tokens_per_node=2)
    sub_trace.id = "sub-1"
    ep = vf.Episode(
        id="ep-sub",
        task=vf.TraceTask(type="test", key="t-sub", data={}),
        traces=[root_trace, sub_trace],
        ok=True,
    )

    mask_prefix_nodes(ep, prefix_nodes=1, trace_id="root-1")
    assert not np.any(root_trace.nodes[0].mask)
    assert root_trace.nodes[0].sampled is False
    assert np.all(root_trace.nodes[1].mask)
    assert root_trace.nodes[1].sampled is True
    assert np.all(sub_trace.nodes[0].mask)
    assert sub_trace.nodes[0].sampled is True


# ── PrefixReplayPool selection & lifecycle tests ──────────────────────────────


def test_pool_disabled_stages_nothing_and_retires_resources():
    seen: list[dict] = []
    pool = PrefixReplayPool({"env": 0.0}, on_snapshots_seen=seen.extend)
    fp = ForkPoint(snapshot={"id": "s1"}, restore_path="/tmp/r1.restore")
    group = [
        _make_episode("env", "g1", 0.0, [fp], ep_id="e1"),
        _make_episode("env", "g1", 1.0, [], ep_id="e2"),
    ]
    pool.record_group("env", _make_task("t1"), 2, group)
    retired = pool.advance_step(next_step=1)
    assert pool.sample_for_env("env", "g") is None
    assert pool.metrics() == {}
    assert [s["id"] for s in seen] == ["s1"]
    assert pool.live_snapshot_ids() == set()
    assert retired == ["/tmp/r1.restore"]


def test_pool_immediately_replays_latest_rollouts_without_waiting_for_next_step():
    pool = PrefixReplayPool({"env": 1.0}, seed=0)
    fp = ForkPoint(snapshot={"id": "s1"}, restore_path="/tmp/s1.restore")
    pool.record_group(
        "env",
        _make_task("t1"),
        2,
        [_make_episode("env", "g1", 1.0, [fp], ep_id="e1"), _make_episode("env", "g1", 0.0, [], ep_id="e2")],
    )
    # Immediately forkable in the same step (no advance_step required).
    picked = pool.sample_for_env("env", "g-fork")
    assert picked is not None
    assert picked.task.key == "t1"
    assert picked.fork_point.snapshot == {"id": "s1"}


def test_pool_natural_stopping_and_unlimited_deep_forking():
    """Uniform-positive groups and zero-variance forked branches stop naturally;
    mixed forked groups deepen cleanly without a max_depth cap."""
    seen: list[dict] = []
    pool = PrefixReplayPool({"env": 1.0}, on_snapshots_seen=seen.extend)

    # Uniform positive at depth 0 -> stopped immediately.
    fp_one = ForkPoint(snapshot={"id": "s_all1"}, restore_path="/tmp/all1.restore")
    pool.record_group(
        "env",
        _make_task("t_all1"),
        2,
        [_make_episode("env", "g1", 1.0, [fp_one], ep_id="e1"), _make_episode("env", "g1", 1.0, [], ep_id="e2")],
    )

    # All-fail dead end at depth 1 -> stopped naturally (no backfill for depth > 0).
    fp_dead = ForkPoint(snapshot={"id": "s_dead"}, restore_path="/tmp/dead.restore")
    pool.record_group(
        "env",
        _make_task("t_dead"),
        2,
        [
            _make_episode("env", "g2", 0.0, [fp_dead], fork_depth=1, ep_id="e3"),
            _make_episode("env", "g2", 0.0, [], fork_depth=1, ep_id="e4"),
        ],
        is_fork=True,
    )

    # Mixed forked group at depth 1 -> eligible and deepens to depth 2 -> depth 3.
    fp_d1 = ForkPoint(snapshot={"id": "s_d1"}, restore_path="/tmp/d1.restore")
    pool.record_group(
        "env",
        _make_task("t_deep"),
        2,
        [
            _make_episode("env", "g3", 0.0, [fp_d1], fork_depth=1, ep_id="e5"),
            _make_episode("env", "g3", 1.0, [], fork_depth=1, ep_id="e6"),
        ],
        is_fork=True,
    )

    fork_d2 = pool.sample_for_env("env", "g-d2")
    assert fork_d2 is not None
    assert fork_d2.task.key == "t_deep"
    assert fork_d2.fork_point.depth == 2

    fp_d2 = ForkPoint(snapshot={"id": "s_d2"}, restore_path="/tmp/d2.restore")
    pool.record_group(
        "env",
        _make_task("t_deep"),
        2,
        [
            _make_episode("env", "g-d2", 0.0, [fp_d2], fork_depth=2, ep_id="e7"),
            _make_episode("env", "g-d2", 1.0, [], fork_depth=2, ep_id="e8"),
        ],
        is_fork=True,
    )
    fork_d3 = pool.sample_for_env("env", "g-d3")
    assert fork_d3 is not None
    assert fork_d3.fork_point.depth == 3

    retired = pool.advance_step(next_step=1)
    assert {s["id"] for s in seen} == {"s_all1", "s_dead", "s_d1", "s_d2"}
    assert pool.live_snapshot_ids() == {"s_d1", "s_d2"}
    assert retired == ["/tmp/all1.restore", "/tmp/dead.restore"]
    assert pool.metrics()["prefix_replay/max_depth"] == 3.0


def test_pool_handles_arbitrary_reward_scales_via_empirical_variance():
    """Groups with rewards outside [0, 1] (e.g. [2.0, 8.0]) are staged by variance, not dropped."""
    pool = PrefixReplayPool({"env": 1.0}, seed=0)
    fp_high_scale = ForkPoint(snapshot={"id": "s_big"}, restore_path="/tmp/s_big.restore")
    pool.record_group(
        "env",
        _make_task("big_scale"),
        2,
        [
            _make_episode("env", "g1", 2.0, [fp_high_scale], ep_id="e1"),
            _make_episode("env", "g1", 8.0, [], ep_id="e2"),
        ],
    )
    picked = pool.sample_for_env("env", "g-out")
    assert picked is not None
    assert picked.task.key == "big_scale"


def test_pool_prioritizes_mixed_and_backfills_from_all_zero_without_replacement():
    pool = PrefixReplayPool({"env": 1.0}, seed=0)

    fp_m = ForkPoint(snapshot={"id": "s_m"}, restore_path="/tmp/s_m.restore")
    fp_z1 = ForkPoint(snapshot={"id": "s_z1"}, restore_path="/tmp/s_z1.restore")
    fp_z2 = ForkPoint(snapshot={"id": "s_z2"}, restore_path="/tmp/s_z2.restore")

    pool.record_group(
        "env",
        _make_task("mixed"),
        2,
        [_make_episode("env", "gm", 1.0, [fp_m], ep_id="e1"), _make_episode("env", "gm", 0.0, [], ep_id="e2")],
    )
    pool.record_group(
        "env",
        _make_task("z1"),
        2,
        [_make_episode("env", "gz1", 0.0, [fp_z1], ep_id="e3"), _make_episode("env", "gz1", 0.0, [], ep_id="e4")],
    )
    pool.record_group(
        "env",
        _make_task("z2"),
        2,
        [_make_episode("env", "gz2", 0.0, [fp_z2], ep_id="e5"), _make_episode("env", "gz2", 0.0, [], ep_id="e6")],
    )

    first = pool.sample_for_env("env", "g-0")
    second = pool.sample_for_env("env", "g-1")
    assert first is not None and first.task.key == "mixed"
    assert second is not None and second.task.key in {"z1", "z2"}

    # Step 0 -> 1 keeps remaining step-0 candidate as latest; step 1 -> 2 evicts idle step-0 leftover.
    assert pool.advance_step(next_step=1) == []
    assert pool.metrics()["prefix_replay/dispatched"] == 2.0
    assert pool.metrics()["prefix_replay/backfilled"] == 1.0

    retired = pool.advance_step(next_step=2)
    kept_zero = second.fork_point.restore_path
    assert retired == sorted({"/tmp/s_z1.restore", "/tmp/s_z2.restore"} - {kept_zero})


def test_pool_supports_multiple_fork_tags_with_per_tag_ratios_and_per_env_configs():
    """One rollout can feed multiple tag buckets; each env & tag uses its own probability."""
    pool = PrefixReplayPool(
        {
            "env_a": {"post_compaction": 0.6, "end_of_rollout": 0.4},
            "env_b": 0.0,
        },
        seed=0,
    )

    # Record 50 tasks on env_a emitting BOTH tags + an unconfigured tag, and 5 tasks on env_b.
    for i in range(50):
        fp_c = ForkPoint(tag="post_compaction", snapshot={"id": f"c-{i}"}, restore_path=f"/tmp/c-{i}.restore")
        fp_e = ForkPoint(tag="end_of_rollout", snapshot={"id": f"e-{i}"}, restore_path=f"/tmp/e-{i}.restore")
        fp_x = ForkPoint(tag="ignored", snapshot={"id": f"x-{i}"}, restore_path=f"/tmp/x-{i}.restore")
        pool.record_group(
            "env_a",
            _make_task(f"a-{i}"),
            2,
            [
                _make_episode("env_a", f"ga-{i}", 1.0, [fp_c, fp_e, fp_x], ep_id=f"ea1-{i}"),
                _make_episode("env_a", f"ga-{i}", 0.0, [], ep_id=f"ea2-{i}"),
            ],
        )

    fp_b = ForkPoint(tag="post_compaction", snapshot={"id": "b-0"}, restore_path="/tmp/b-0.restore")
    pool.record_group(
        "env_b",
        _make_task("b-0"),
        2,
        [
            _make_episode("env_b", "gb-0", 1.0, [fp_b], ep_id="eb1"),
            _make_episode("env_b", "gb-0", 0.0, [], ep_id="eb2"),
        ],
    )

    # Unconfigured tag and disabled env_b are immediately retired (not held live).
    live = pool.live_snapshot_ids()
    assert "b-0" not in live
    assert "x-0" not in live
    assert "c-0" in live and "e-0" in live
    assert pool.sample_for_env("env_b", "g-b") is None

    # Sample 40 forks from env_a: both tags are drawn roughly 60/40.
    picked_tags = []
    for i in range(40):
        fork = pool.sample_for_env("env_a", f"g-{i}")
        assert fork is not None
        picked_tags.append(fork.fork_point.tag)

    compaction_count = picked_tags.count("post_compaction")
    end_count = picked_tags.count("end_of_rollout")
    assert compaction_count > 0 and end_count > 0
    assert compaction_count > end_count  # 0.6 vs 0.4

    pool.advance_step(next_step=1)
    m = pool.metrics()
    assert m["prefix_replay/dispatched"] == 40.0
    assert m["prefix_replay/dispatched/post_compaction"] == float(compaction_count)
    assert m["prefix_replay/dispatched/end_of_rollout"] == float(end_count)

    # Live reconfigure dropping end_of_rollout retires its remaining candidates immediately.
    pool.reconfigure({"env_a": {"post_compaction": 0.25}, "env_b": 0.0})
    retired = pool.drain_restore_paths()
    assert any(p.startswith("/tmp/e-") for p in retired)


def test_pool_deduplicates_per_task_and_filters_by_tag():
    pool = PrefixReplayPool({"env": {"post_compaction": 1.0}}, seed=0)

    fp_low = ForkPoint(tag="post_compaction", snapshot={"id": "s_low"}, restore_path="/tmp/low.restore")
    fp_high = ForkPoint(tag="post_compaction", snapshot={"id": "s_high"}, restore_path="/tmp/high.restore")
    fp_wrong_tag = ForkPoint(tag="end_of_rollout", snapshot={"id": "s_wrong"}, restore_path="/tmp/wrong.restore")

    pool.record_group(
        "env",
        _make_task("dup"),
        4,
        [
            _make_episode("env", "g1", 1.0, [fp_low], ep_id="e1"),
            _make_episode("env", "g1", 0.0, [fp_wrong_tag], ep_id="e2"),
            _make_episode("env", "g1", 0.0, [], ep_id="e3"),
            _make_episode("env", "g1", 0.0, [], ep_id="e4"),
        ],
    )
    pool.record_group(
        "env",
        _make_task("dup"),
        2,
        [_make_episode("env", "g2", 1.0, [fp_high], ep_id="e5"), _make_episode("env", "g2", 0.0, [], ep_id="e6")],
    )

    retired = pool.drain_restore_paths()
    assert retired == ["/tmp/low.restore", "/tmp/wrong.restore"]
    assert pool.live_snapshot_ids() == {"s_high"}

    chosen = pool.sample_for_env("env", "g-tag")
    assert chosen is not None
    assert chosen.fork_point.snapshot == {"id": "s_high"}
    assert pool.sample_for_env("env", "g-none") is None


def test_pool_samples_uniformly_including_succeeded_rollouts():
    """In mixed groups, both succeeded and failed rollouts with fork points can be selected."""
    picked_tags: set[str] = set()
    for seed in range(20):
        pool = PrefixReplayPool({"env": 1.0}, seed=seed)
        fp_pass = ForkPoint(restore_path="/tmp/pass.restore")
        fp_fail = ForkPoint(restore_path="/tmp/fail.restore")
        pool.record_group(
            "env",
            _make_task("t1"),
            2,
            [
                _make_episode("env", "g1", 1.0, [fp_pass], ep_id="e1"),
                _make_episode("env", "g1", 0.0, [fp_fail], ep_id="e2"),
            ],
        )
        chosen = pool.sample_for_env("env", "g-pick")
        assert chosen is not None
        picked_tags.add(chosen.fork_point.restore_path)
    assert picked_tags == {"/tmp/pass.restore", "/tmp/fail.restore"}


def test_pool_protects_shared_restore_paths_until_release():
    pool = PrefixReplayPool({"env": 1.0}, seed=0)
    fp_old = ForkPoint(snapshot={"id": "s_old"}, restore_path="/tmp/shared.restore")
    fp_new = ForkPoint(snapshot={"id": "s_new"}, restore_path="/tmp/shared.restore")
    pool.record_group(
        "env",
        _make_task("t-shared"),
        2,
        [
            _make_episode("env", "g1", 1.0, [fp_old, fp_new], ep_id="e1"),
            _make_episode("env", "g1", 0.0, [], ep_id="e2"),
        ],
    )
    # Only fp_new (last matching per rollout) is kept live; shared restore_path stays protected.
    assert pool.live_snapshot_ids() == {"s_new"}
    assert pool.drain_restore_paths() == []

    picked = pool.sample_for_env("env", "g-fork")
    assert picked is not None
    assert picked.fork_point.snapshot == {"id": "s_new"}
    assert pool.drain_restore_paths() == []

    pool.release_groups(["g-fork"])
    assert pool.live_snapshot_ids() == set()
    assert pool.drain_restore_paths() == ["/tmp/shared.restore"]


# ── TrainSource integration tests ─────────────────────────────────────────────


def _make_mock_env(name: str, tasks: list[vf.Task], *, ratio: float = 1.0, group_size: int = 2, curriculum=None):
    env = MagicMock()
    env.name = name
    env.tasks = tasks
    env.num_tasks = len(tasks)
    env.config = SimpleNamespace(
        ratio=ratio,
        group_size=group_size,
        curriculum=curriculum or CurriculumConfig(),
    )
    return env


def test_train_source_dispatches_forked_groups_and_preserves_multi_env_ratios():
    env_a = _make_mock_env("env_a", [_make_task(f"a{i}") for i in range(4)], ratio=1.0)
    env_b = _make_mock_env("env_b", [_make_task(f"b{i}") for i in range(4)], ratio=1.0)

    pool = PrefixReplayPool({"env_a": 1.0, "env_b": 0.0}, seed=0)
    source = TrainSource([env_a, env_b], prefix_replay=pool)

    fp = ForkPoint(
        snapshot={"id": "snap-a"},
        restore_path="/tmp/snap-a.restore",
    )
    pool.record_group(
        "env_a",
        env_a.tasks[0],
        2,
        [_make_episode("env_a", "g0", 1.0, [fp], ep_id="e1"), _make_episode("env_a", "g0", 0.0, [], ep_id="e2")],
    )

    draws = [source.next_task(step=0) for _ in range(10)]
    env_names = [req.env_name for req in draws]
    assert "env_b" in env_names
    forked = [req for req in draws if req.fork_point is not None]
    assert len(forked) == 1
    assert forked[0].env_name == "env_a"
    assert forked[0].task.key == "a0"
    assert forked[0].fork_point["restore_path"] == "/tmp/snap-a.restore"

    # Standard checkpoint state_dict excludes forked open groups.
    saved_open = source.state_dict()["open_groups"]
    assert len(saved_open) == 9

    source.close_groups([forked[0].group_id])
    assert pool.live_snapshot_ids() == set()
    assert pool.drain_restore_paths() == ["/tmp/snap-a.restore"]

    pool.advance_step(next_step=1)
    assert source.metrics()["prefix_replay/dispatched"] == 1.0


def test_forked_groups_do_not_contaminate_difficulty_pool_sampler():
    env = _make_mock_env(
        "test_env",
        [_make_task(f"k{i}") for i in range(4)],
        curriculum=CurriculumConfig(sampler=DifficultyPoolSamplerConfig()),
    )

    pool = PrefixReplayPool({"test_env": 1.0}, seed=0)
    source = TrainSource([env], prefix_replay=pool)
    sampler = source.curricula["test_env"].sampler

    req0 = source.next_task(step=0)
    fp = ForkPoint(restore_path="/tmp/check.restore")
    fresh_group = [
        _make_episode("test_env", req0.group_id, 1.0, [fp], ep_id="e1"),
        _make_episode("test_env", req0.group_id, 0.0, [], ep_id="e2"),
    ]
    for ep in fresh_group:
        ep.task = TaskHead(type="test", key=req0.task.key)
    source.on_result(fresh_group)
    source.close_groups([req0.group_id])
    assert sampler.task_pass_rates[req0.task.key] == pytest.approx(0.5)

    # Immediately forked group scores 1.0 -> must NOT overwrite sampler difficulty.
    fork_req = source.next_task(step=0)
    assert fork_req.fork_point is not None
    assert fork_req.task.key == req0.task.key

    forked_group = [
        _make_episode("test_env", fork_req.group_id, 1.0, [], fork_depth=1, ep_id="e3"),
        _make_episode("test_env", fork_req.group_id, 1.0, [], fork_depth=1, ep_id="e4"),
    ]
    for ep in forked_group:
        ep.task = TaskHead(type="test", key=fork_req.task.key)
    source.on_result(forked_group)
    assert sampler.task_pass_rates[req0.task.key] == pytest.approx(0.5)


def test_adopted_resumed_groups_respect_fork_depth_and_stage_or_cleanup():
    env = _make_mock_env(
        "test_env",
        [_make_task(f"k{i}") for i in range(4)],
        curriculum=CurriculumConfig(sampler=DifficultyPoolSamplerConfig()),
    )

    seen: list[dict] = []
    pool = PrefixReplayPool({"test_env": 1.0}, seed=0, on_snapshots_seen=seen.extend)
    source = TrainSource([env], prefix_replay=pool)
    sampler = source.curricula["test_env"].sampler
    sampler.task_pass_rates["k0"] = 0.25

    source.adopt_open_groups({"g-resumed-fork": ("test_env", "k0", 2), "g-resumed-fresh": ("test_env", "k1", 2)}, [])

    fp_fork = ForkPoint(snapshot={"id": "s-resumed-fork"}, restore_path="/tmp/s-rf.restore")
    resumed_fork = [
        _make_episode("test_env", "g-resumed-fork", 1.0, [fp_fork], fork_depth=1, ep_id="rf1"),
        _make_episode("test_env", "g-resumed-fork", 1.0, [], fork_depth=1, ep_id="rf2"),
    ]
    for ep in resumed_fork:
        ep.task = TaskHead(type="test", key="k0")
    source.on_result(resumed_fork)
    assert sampler.task_pass_rates["k0"] == pytest.approx(0.25)

    fp_fresh = ForkPoint(snapshot={"id": "s-resumed-fresh"}, restore_path="/tmp/s-fresh.restore")
    resumed_fresh = [
        _make_episode("test_env", "g-resumed-fresh", 1.0, [fp_fresh], ep_id="rf3"),
        _make_episode("test_env", "g-resumed-fresh", 0.0, [], ep_id="rf4"),
    ]
    for ep in resumed_fresh:
        ep.task = TaskHead(type="test", key="k1")
    source.on_result(resumed_fresh)

    assert {s["id"] for s in seen} == {"s-resumed-fork", "s-resumed-fresh"}
    assert pool.live_snapshot_ids() == {"s-resumed-fresh"}

    picked = pool.sample_for_env("test_env", "g-picked")
    assert picked is not None
    assert picked.task.key == "k1"
    assert picked.fork_point.snapshot == {"id": "s-resumed-fresh"}


# ── Worker restore tests ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_worker_rejects_fork_point_without_restore():
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig

    from prime_rl.env.types import RunRequest
    from prime_rl.env.worker import EnvWorker

    worker = EnvWorker.__new__(EnvWorker)
    worker._build_task = lambda task_data: _make_task("k0")
    worker.env = SimpleNamespace(slots=lambda task: (SimpleNamespace(traces=[]),), run_slot=AsyncMock())
    worker._gate = None
    worker._slots = {}
    worker.frontend = SimpleNamespace(send_multipart=AsyncMock())

    fp = ForkPoint(prefix_nodes=1, tag="end_of_rollout")
    req = RunRequest(
        task_data={},
        client=EvalClientConfig(),
        model="test-model",
        sampling=SamplingConfig(),
        env_name="test_env",
        group_id="g1",
        fork_point=fp.model_dump(mode="json"),
    )
    with pytest.raises(ValueError, match="requires a restore_path or restore payload"):
        await worker._run(req, b"client-1", b"req-1")


@pytest.mark.asyncio
async def test_worker_inline_episode_restore_point_mints_fresh_ids_and_masks_prefix():
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig

    from prime_rl.env.types import RunRequest
    from prime_rl.env.worker import EnvWorker

    inline_point = {
        "episode_point": 1,
        "episode_id": "parent-ep",
        "calls": [
            {"state": "running", "trace": {"id": "parent-t1", "nodes": [{}, {}]}},
            {"state": "finished", "trace": {"id": "parent-t2", "nodes": [{}]}},
        ],
        "snapshots": [{"id": "s-inline"}],
    }

    captured_slots = []

    async def _run_slot(slot, ctx, gate, on_trace=None):
        captured_slots.append(slot)
        t1_id = slot.restore["calls"][0]["trace"]["id"]
        t2_id = slot.restore["calls"][1]["trace"]["id"]
        t1 = _make_real_trace(num_nodes=3, tokens_per_node=2)
        t1.id = t1_id
        t2 = _make_real_trace(num_nodes=1, tokens_per_node=2)
        t2.id = t2_id
        return vf.Episode(
            id=slot.id,
            task=vf.TraceTask(type="test", key="k0", data={}),
            traces=[t1, t2],
            reward=1.0,
        )

    worker = EnvWorker.__new__(EnvWorker)
    worker._build_task = lambda task_data: _make_task("k0")
    worker.env = SimpleNamespace(run_slot=_run_slot)
    worker._gate = None
    worker._slots = {}
    worker.frontend = SimpleNamespace(send_multipart=AsyncMock())

    fp = ForkPoint(restore=inline_point)
    req = RunRequest(
        task_data={},
        client=EvalClientConfig(),
        model="test-model",
        sampling=SamplingConfig(),
        env_name="test_env",
        group_id="g1",
        fork_point=fp.model_dump(mode="json"),
    )
    resp = await worker._run(req, b"client-1", b"req-1")
    assert len(captured_slots) == 1
    slot = captured_slots[0]
    assert slot.id != "parent-ep"
    assert slot.restore["episode_id"] == slot.id
    assert slot.restore["calls"][0]["trace"]["id"] != "parent-t1"
    assert slot.restore["calls"][1]["trace"]["id"] != "parent-t2"
    assert resp.head is not None
    assert resp.head["traces"][0]["info"][FORK_DEPTH_KEY] == 1
    assert resp.head["traces"][0]["trainable_tokens"] == 2
    assert resp.head["traces"][1]["trainable_tokens"] == 0

    async def _run_slot_diverged(slot, ctx, gate, on_trace=None):
        fresh = _make_real_trace(num_nodes=2, tokens_per_node=2)
        fresh.id = "brand-new-trace"
        return vf.Episode(
            id=slot.id,
            task=vf.TraceTask(type="test", key="k0", data={}),
            traces=[fresh],
            reward=1.0,
        )

    worker.env = SimpleNamespace(run_slot=_run_slot_diverged)
    resp_diverged = await worker._run(req, b"client-1", b"req-2")
    assert resp_diverged.head is not None
    assert FORK_DEPTH_KEY not in resp_diverged.head["traces"][0]["info"]
    assert resp_diverged.head["traces"][0]["trainable_tokens"] == 4


@pytest.mark.asyncio
async def test_worker_checkpoint_resume_of_forked_episode_preserves_identity_and_post_fork_tokens(tmp_path):
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig

    from prime_rl.env.types import RunRequest
    from prime_rl.env.worker import EnvWorker, write_restores
    from prime_rl.utils.pathing import set_save_root

    restore_dir = tmp_path / "restores"
    (ckpt_path,) = write_restores(
        restore_dir,
        [("resumed-ep-id", {"id": "resumed-trace-id", "nodes": [{}, {}]})],
    )
    assert ckpt_path is not None

    captured_slots = []

    async def _run_slot(slot, ctx, gate, on_trace=None):
        captured_slots.append(slot)
        t = _make_real_trace(num_nodes=3, tokens_per_node=2)
        t.id = "resumed-trace-id"
        # Original prefix had 1 node; node 1 was generated post-fork pre-checkpoint; node 2 post-resume.
        t.info[FORK_PREFIX_NODES_KEY] = 1
        return vf.Episode(
            id=slot.id,
            task=vf.TraceTask(type="test", key="k0", data={}),
            traces=[t],
            reward=1.0,
        )

    worker = EnvWorker.__new__(EnvWorker)
    worker._build_task = lambda task_data: _make_task("k0")
    worker.env = SimpleNamespace(run_slot=_run_slot)
    worker._gate = None
    worker._slots = {}
    worker.frontend = SimpleNamespace(send_multipart=AsyncMock())

    fp = ForkPoint(restore_path="/unused/parent.restore", depth=2)
    req = RunRequest(
        task_data={},
        client=EvalClientConfig(),
        model="test-model",
        sampling=SamplingConfig(),
        env_name="test_env",
        group_id="g1",
        restore=str(ckpt_path),
        fork_point=fp.model_dump(mode="json"),
    )
    set_save_root(tmp_path)
    try:
        resp = await worker._run(req, b"client-1", b"req-resume")
    finally:
        set_save_root(None)

    assert captured_slots[0].id == "resumed-ep-id"
    assert captured_slots[0].restore["id"] == "resumed-trace-id"
    assert resp.head is not None
    # Node 0 (original pre-fork prefix) is masked; nodes 1 & 2 (post-fork pre- & post-ckpt) stay trainable.
    assert resp.head["traces"][0]["trainable_tokens"] == 4
    assert resp.head["traces"][0]["info"][FORK_DEPTH_KEY] == 2


# ── File confinement & SnapshotLedger single-owner tests ──────────────────────


def test_cleanup_prefix_replay_files_confines_restore_paths(tmp_path):
    from prime_rl.orchestrator.orchestrator import Orchestrator

    out_dir = tmp_path / "run_out"
    pr_dir = out_dir / "prefix_replay"
    pr_dir.mkdir(parents=True)
    inside = pr_dir / "ep.restore"
    inside.write_text("ok")

    # Sibling files outside prefix_replay/ or with non-.restore suffix must NEVER be deleted.
    root_restore = out_dir / "ep.restore"
    root_restore.write_text("do-not-delete-root")
    non_restore = pr_dir / "progress.pt"
    non_restore.write_text("do-not-delete-pt")
    ckpt_dir = tmp_path / "ckpt_root" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    ckpt_unrelated = ckpt_dir / "progress.pt"
    ckpt_unrelated.write_text("do-not-delete-ckpt")

    outside = tmp_path / "outside.restore"
    outside.write_text("do-not-delete")

    escape_link = pr_dir / "escape.restore"
    escape_link.symlink_to(outside)

    orch = Orchestrator.__new__(Orchestrator)
    orch.config = SimpleNamespace(output_dir=out_dir)
    orch.ckpt_manager = SimpleNamespace(ckpt_dir=ckpt_dir)

    orch.cleanup_prefix_replay_files(
        [
            str(inside),
            str(root_restore),
            str(non_restore),
            str(ckpt_unrelated),
            str(outside),
            str(escape_link),
        ]
    )

    assert not inside.exists()
    assert root_restore.exists()
    assert non_restore.exists()
    assert ckpt_unrelated.exists()
    assert outside.exists()
    assert escape_link.exists()


@pytest.mark.asyncio
async def test_snapshot_ledger_single_owner_protects_live_and_sweeps_retired_and_crashed(tmp_path):
    from prime_rl.orchestrator.ckpt import SnapshotLedger

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    ledger = SnapshotLedger(ckpt_dir / "snapshots.json")

    pool = PrefixReplayPool(
        {"test_env": 1.0},
        seed=0,
        on_snapshots_seen=ledger.orphan,
    )
    fp_live = ForkPoint(snapshot={"id": "s-live"}, restore_path="/tmp/s-live.restore")
    fp_discarded = ForkPoint(snapshot={"id": "s-discarded"}, restore_path="/tmp/s-discarded.restore")

    pool.record_group(
        "test_env",
        _make_task("k0"),
        2,
        [
            _make_episode("test_env", "g0", 1.0, [fp_live], ep_id="e0"),
            _make_episode("test_env", "g0", 0.0, [], ep_id="e1"),
        ],
    )
    pool.record_group(
        "test_env",
        _make_task("k1"),
        2,
        [
            _make_episode("test_env", "g1", 1.0, [fp_discarded], ep_id="e2"),
            _make_episode("test_env", "g1", 1.0, [], ep_id="e3"),
        ],
    )

    assert pool.live_snapshot_ids() == {"s-live"}
    assert {s["id"] for s in ledger.orphans} == {"s-live", "s-discarded"}

    deleted_ids: list[str] = []

    async def _discard(snaps: list[dict]) -> list[str]:
        ids = [s["id"] for s in snaps]
        deleted_ids.extend(ids)
        return ids

    n = await ledger.sweep(ckpt_dir, _discard, held_ids=pool.live_snapshot_ids())
    assert n == 1
    assert deleted_ids == ["s-discarded"]
    assert [s["id"] for s in ledger.orphans] == ["s-live"]

    pool.advance_step(next_step=1)
    assert pool.metrics()["prefix_replay/snapshots_emitted"] == 2.0
    assert pool.live_snapshot_ids() == {"s-live"}

    reloaded = SnapshotLedger(ckpt_dir / "snapshots.json")
    deleted_ids.clear()
    n2 = await reloaded.sweep(ckpt_dir, _discard, held_ids=set())
    assert n2 == 1
    assert deleted_ids == ["s-live"]
    assert reloaded.orphans == []


@pytest.mark.asyncio
async def test_snapshot_ledger_sweep_preserves_concurrent_orphan(tmp_path):
    from prime_rl.orchestrator.ckpt import SnapshotLedger

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    ledger = SnapshotLedger(ckpt_dir / "snapshots.json")
    ledger.orphan([{"id": "s-held"}, {"id": "s-sweep-ok"}])

    async def _discard(snaps: list[dict]) -> list[str]:
        ledger.orphan([{"id": "s-new-during-await"}])
        return ["s-sweep-ok"]

    n = await ledger.sweep(ckpt_dir, _discard, held_ids={"s-held"})
    assert n == 1
    assert {s["id"] for s in ledger.orphans} == {"s-held", "s-new-during-await"}
    reloaded = SnapshotLedger(ckpt_dir / "snapshots.json")
    assert {s["id"] for s in reloaded.orphans} == {"s-held", "s-new-during-await"}


@pytest.mark.asyncio
async def test_snapshot_ledger_retains_held_snapshot_from_gone_step_in_orphans(tmp_path):
    from prime_rl.orchestrator.ckpt import SnapshotLedger

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    ledger = SnapshotLedger(ckpt_dir / "snapshots.json")
    ledger.record(1, [{"id": "s-held-from-gone"}, {"id": "s-gone"}])

    deleted: list[str] = []

    async def _discard(snaps: list[dict]) -> list[str]:
        ids = [s["id"] for s in snaps]
        deleted.extend(ids)
        return ids

    n = await ledger.sweep(ckpt_dir, _discard, held_ids={"s-held-from-gone"})
    assert n == 1
    assert deleted == ["s-gone"]
    assert 1 not in ledger.steps
    assert [s["id"] for s in ledger.orphans] == ["s-held-from-gone"]

    deleted.clear()
    n2 = await ledger.sweep(ckpt_dir, _discard, held_ids=set())
    assert n2 == 1
    assert deleted == ["s-held-from-gone"]
    assert ledger.orphans == []


def test_adopt_in_use_protects_resumed_fork_snapshots_until_group_closes():
    pool = PrefixReplayPool({"test_env": 0.5})
    fp = ForkPoint(snapshot={"id": "s-adopted"}, restore_path="/tmp/adopted.restore")
    pool.adopt_in_use("g-adopted", "test_env", _make_task("k0"), 4, fp.model_dump(mode="json"))

    assert pool.live_snapshot_ids() == {"s-adopted"}
    pool.release_groups(["g-adopted"])
    assert pool.live_snapshot_ids() == set()
    assert pool.drain_restore_paths() == ["/tmp/adopted.restore"]


@pytest.mark.asyncio
async def test_worker_spills_inline_fork_restore_to_disk_and_preserves_snapshots(tmp_path):
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig

    from prime_rl.env.types import RunRequest, TrainRequest
    from prime_rl.env.worker import EnvWorker, read_restore
    from prime_rl.orchestrator.orchestrator import Orchestrator
    from prime_rl.utils.pathing import set_save_root

    inline_restore = {
        "episode_point": 1,
        "episode_id": "ep-parent",
        "calls": [{"state": "running", "trace": {"id": "t-parent", "nodes": [{}, {}]}}],
        "snapshots": [{"id": "s-box"}, {"id": "s-tool"}],
    }

    async def _run_slot(slot, ctx, gate, on_trace=None):
        trace = _make_real_trace(num_nodes=3, tokens_per_node=2)
        emit_fork_point(trace, ForkPoint(tag="post_compaction", restore=inline_restore, prefix_nodes=2))
        return vf.Episode(
            id="ep-parent",
            task=vf.TraceTask(type="test", key="k0", data={}),
            traces=[trace],
            reward=1.0,
        )

    worker = EnvWorker.__new__(EnvWorker)
    worker._build_task = lambda task_data: _make_task("k0")
    worker.env = SimpleNamespace(slots=lambda task: (SimpleNamespace(traces=[]),), run_slot=_run_slot)
    worker._gate = None
    worker._slots = {}
    worker._kept = {}
    worker.frontend = SimpleNamespace(send_multipart=AsyncMock())

    req = RunRequest(
        task_data={},
        client=EvalClientConfig(),
        model="test-model",
        sampling=SamplingConfig(),
        train=TrainRequest(algo={}),
        env_name="test_env",
        group_id="g1",
    )

    set_save_root(tmp_path)
    try:
        resp = await worker._run(req, b"client-1", b"req-spill")
        assert resp.head is not None
        fps = extract_fork_points(resp.head["traces"][0]["info"])
        assert len(fps) == 1
        spilled = fps[0]
        # Inline payload stripped from EpisodeHead; spilled file + all snapshots preserved.
        assert spilled.restore is None
        assert spilled.restore_path is not None
        assert spilled.restore_path.startswith(str((tmp_path / "prefix_replay").resolve()))
        assert {s["id"] for s in spilled.all_snapshots()} == {"s-box", "s-tool"}

        loaded = read_restore(spilled.restore_path)
        assert loaded is not None
        _, point = loaded
        assert point == inline_restore

        # Eval rollout (train=None) must NOT spill .restore files to disk and must strip inline restore.
        eval_req = RunRequest(
            task_data={},
            client=EvalClientConfig(),
            model="test-model",
            sampling=SamplingConfig(),
            env_name="test_env",
            group_id="g-eval",
        )
        eval_resp = await worker._run(eval_req, b"client-1", b"req-eval")
        assert eval_resp.head is not None
        eval_fps = extract_fork_points(eval_resp.head["traces"][0]["info"])
        assert len(eval_fps) == 1
        assert eval_fps[0].restore is None
        assert eval_fps[0].restore_path is None
        assert len(list((tmp_path / "prefix_replay").glob("*.restore"))) == 1
    finally:
        set_save_root(None)

    # Orchestrator's confined cleanup unlinks files under output_dir or separate ckpt_dir.
    orch = Orchestrator.__new__(Orchestrator)
    orch.config = SimpleNamespace(output_dir=tmp_path / "other_output")
    orch.ckpt_manager = SimpleNamespace(ckpt_dir=tmp_path / "checkpoints")
    orch.cleanup_prefix_replay_files([spilled.restore_path])
    assert not (tmp_path / "prefix_replay" / f"{spilled.restore_path.rsplit('/', 1)[-1]}").exists()


# ── Structured tag config, heuristics & deep-fork worker tests ────────────────


def test_structured_prefix_replay_tag_config_validation_and_live_diff():
    from prime_rl.utils.diff import diff_config

    env = {"taskset": {"id": "harbor"}}
    cfg = TrainConfig.model_validate(
        {
            "prefix_replay": {
                "post_compaction": {
                    "ratio": 0.25,
                    "group": "inv_pass_rate",
                    "rollout": "adv_sq",
                    "position": "early",
                },
                "end_of_rollout": 0.10,
            },
            "source": [
                {"name": "swe", "env": env},
                {
                    "name": "math",
                    "env": env,
                    "prefix_replay": {"end_of_rollout": {"ratio": 0.20, "position": "last"}},
                },
            ],
        }
    )

    swe_tags = prefix_replay_tag_configs(cfg.source[0].prefix_replay)
    assert set(swe_tags) == {"post_compaction", "end_of_rollout"}
    assert swe_tags["post_compaction"] == PrefixReplayTagConfig(
        ratio=0.25, group="inv_pass_rate", rollout="adv_sq", position="early"
    )
    assert swe_tags["end_of_rollout"] == PrefixReplayTagConfig(ratio=0.10)
    assert prefix_replay_tag_ratios(cfg.source[0].prefix_replay) == {"post_compaction": 0.25, "end_of_rollout": 0.10}

    math_tags = prefix_replay_tag_configs(cfg.source[1].prefix_replay)
    assert set(math_tags) == {"end_of_rollout"}
    assert math_tags["end_of_rollout"].position == "last"

    # Reject missing ratio inside table, sum > 1.0, bool ratio inside table, and unknown strategy.
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(
            {
                "prefix_replay": {"a": {"rollout": "adv_sq"}},
                "source": [{"env": env}],
            }
        )
    with pytest.raises(ValueError, match="<= 1.0"):
        TrainConfig.model_validate(
            {
                "prefix_replay": {"a": {"ratio": 0.7}, "b": 0.4},
                "source": [{"env": env}],
            }
        )
    with pytest.raises(ValueError, match="bool"):
        TrainConfig.model_validate(
            {
                "prefix_replay": {"a": {"ratio": True}},
                "source": [{"env": env}],
            }
        )
    with pytest.raises(ValueError):
        TrainConfig.model_validate(
            {
                "prefix_replay": {"a": {"ratio": 0.2, "rollout": "unknown"}},
                "source": [{"env": env}],
            }
        )

    # Live config diff accepts swapping strategy / float <-> table without frozen errors
    # (keeping auto-checkpointed tags present at ratio 0.0 preserves frozen checkpoint flags).
    cfg2 = TrainConfig.model_validate(
        {
            "prefix_replay": {
                "post_compaction": {"ratio": 0.30, "rollout": "abs_adv", "position": "late"},
                "end_of_rollout": 0.0,
            },
            "source": [
                {"name": "swe", "env": env},
                {"name": "math", "env": env, "prefix_replay": {"end_of_rollout": 0.0}},
            ],
        }
    )
    diff = diff_config(cfg, cfg2)
    assert not diff.frozen
    assert any("prefix_replay" in c.path for c in diff.changes)


@pytest.mark.parametrize(
    ("strategy", "expected_favored"),
    [
        ("inv_pass_rate", "hard"),
        ("variance", "mid"),
        ("abs_adv", "mid"),
    ],
)
def test_pool_group_selection_strategies(strategy, expected_favored):
    """Compare hard (1/16 pass) vs mid (8/16 pass) group selection under each strategy."""
    counts = Counter()
    for trial in range(400):
        pool = PrefixReplayPool(
            {"env": {"t": PrefixReplayTagConfig(ratio=1.0, group=strategy)}},
            seed=trial,
        )
        hard_group = [
            _make_episode(
                "env",
                "gh",
                1.0 if i == 0 else 0.0,
                [ForkPoint(tag="t", restore_path=f"/tmp/h{i}.restore")],
                ep_id=f"h{i}",
            )
            for i in range(16)
        ]
        mid_group = [
            _make_episode(
                "env",
                "gm",
                1.0 if i < 8 else 0.0,
                [ForkPoint(tag="t", restore_path=f"/tmp/m{i}.restore")],
                ep_id=f"m{i}",
            )
            for i in range(16)
        ]
        pool.record_group("env", _make_task("hard"), 16, hard_group)
        pool.record_group("env", _make_task("mid"), 16, mid_group)
        picked = pool.sample_for_env("env", f"g-{trial}")
        assert picked is not None
        counts[picked.task.key] += 1

    if expected_favored == "hard":
        # inv_pass_rate: hard weight = 16, mid weight = 2 -> ~89% hard.
        assert counts["hard"] > 300
    elif strategy == "variance":
        # variance: hard = 15/256 (~0.059), mid = 0.25 -> ~81% mid.
        assert counts["mid"] > 280
    else:
        # abs_adv (std): hard = sqrt(15)/16 (~0.242), mid = 0.5 -> ~67% mid (flatter than variance).
        assert 220 < counts["mid"] < 320

    # uniform gives ~50/50 across mixed groups.
    u_counts = Counter()
    for trial in range(400):
        pool = PrefixReplayPool({"env": {"t": PrefixReplayTagConfig(ratio=1.0, group="uniform")}}, seed=trial)
        hard_group = [
            _make_episode(
                "env",
                "gh",
                1.0 if i == 0 else 0.0,
                [ForkPoint(tag="t", restore_path=f"/tmp/h{i}.restore")],
                ep_id=f"h{i}",
            )
            for i in range(16)
        ]
        mid_group = [
            _make_episode(
                "env",
                "gm",
                1.0 if i < 8 else 0.0,
                [ForkPoint(tag="t", restore_path=f"/tmp/m{i}.restore")],
                ep_id=f"m{i}",
            )
            for i in range(16)
        ]
        pool.record_group("env", _make_task("hard"), 16, hard_group)
        pool.record_group("env", _make_task("mid"), 16, mid_group)
        picked = pool.sample_for_env("env", f"g-{trial}")
        assert picked is not None
        u_counts[picked.task.key] += 1
    assert 150 < u_counts["hard"] < 250


def test_pool_rollout_selection_strategies():
    """Verify abs_adv (50/50), adv_sq (rare outlier), best, worst, and uniform."""

    def _run(strategy, n_pass, trials=500):
        picked_pass = 0
        for trial in range(trials):
            pool = PrefixReplayPool(
                {"env": {"t": PrefixReplayTagConfig(ratio=1.0, rollout=strategy)}},
                seed=trial,
            )
            group = [
                _make_episode(
                    "env",
                    "g",
                    1.0 if i < n_pass else 0.0,
                    [ForkPoint(tag="t", restore_path=f"/tmp/{'pass' if i < n_pass else 'fail'}-{i}.restore")],
                    ep_id=f"e{i}",
                )
                for i in range(16)
            ]
            pool.record_group("env", _make_task("task"), 16, group)
            fork = pool.sample_for_env("env", f"g-{trial}")
            assert fork is not None
            if fork.fork_point.restore_path and "/pass-" in fork.fork_point.restore_path:
                picked_pass += 1
        return picked_pass / trials

    # abs_adv: exact 50/50 pass/fail on BOTH 1/16 (hard) and 15/16 (pass^k) groups.
    assert 0.42 < _run("abs_adv", n_pass=1) < 0.58
    assert 0.42 < _run("abs_adv", n_pass=15) < 0.58

    # adv_sq: ~15/16 (93.75%) rare pass on 1/16; ~1/16 (6.25%) pass (~94% rare fail) on 15/16.
    assert _run("adv_sq", n_pass=1) > 0.88
    assert _run("adv_sq", n_pass=15) < 0.12

    # uniform: follows group pass rate (~1/16).
    assert _run("uniform", n_pass=1) < 0.12

    # best / worst are deterministic on binary rewards.
    assert _run("best", n_pass=1, trials=50) == 1.0
    assert _run("worst", n_pass=15, trials=50) == 0.0


def test_pool_position_selection_strategies_and_immediate_retirement():
    """Verify first/last/early/late/uniform position selection and immediate retirement of unchosen restores."""

    def _sample_positions(strategy, trials=400):
        counts = Counter()
        for trial in range(trials):
            pool = PrefixReplayPool(
                {"env": {"t": PrefixReplayTagConfig(ratio=1.0, position=strategy)}},
                seed=trial,
            )
            fps = [ForkPoint(tag="t", prefix_nodes=i, restore_path=f"/tmp/p{i}.restore") for i in range(4)]
            group = [
                _make_episode("env", "g", 1.0, fps, ep_id="e0"),
                _make_episode("env", "g", 0.0, [], ep_id="e1"),
            ]
            pool.record_group("env", _make_task("task"), 2, group)
            # Unchosen 3 positions are retired immediately at record_group time.
            retired = pool.drain_restore_paths()
            assert len(retired) == 3
            fork = pool.sample_for_env("env", "g-out")
            assert fork is not None
            pos = fork.fork_point.prefix_nodes
            assert pos is not None
            assert f"/tmp/p{pos}.restore" not in retired
            counts[pos] += 1
        return counts

    assert _sample_positions("first", trials=20) == {0: 20}
    assert _sample_positions("last", trials=20) == {3: 20}

    early = _sample_positions("early")
    assert early[0] > early[3] * 2

    late = _sample_positions("late")
    assert late[3] > late[0] * 2

    uniform = _sample_positions("uniform")
    assert all(60 < uniform[i] < 140 for i in range(4))


@pytest.mark.asyncio
async def test_worker_strips_inherited_fork_points_and_preserves_multi_depth(tmp_path):
    """Deep forks strip inherited FORK_POINTS_KEY on restore and stamp fork_point.depth."""
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig

    from prime_rl.env.types import RunRequest
    from prime_rl.env.worker import EnvWorker, write_restores
    from prime_rl.utils.pathing import set_save_root

    restore_dir = tmp_path / "restores"
    parent_point = {
        "episode_point": 1,
        "episode_id": "parent-ep",
        "calls": [
            {
                "state": "running",
                "trace": {
                    "id": "parent-t1",
                    "nodes": [{}, {}],
                    "info": {
                        FORK_POINTS_KEY: [{"tag": "post_compaction", "restore_path": "/old/stale.restore"}],
                        "keep_me": True,
                    },
                },
            }
        ],
    }
    (restore_path,) = write_restores(restore_dir, [("parent-ep", parent_point)])
    assert restore_path is not None

    captured_slots = []

    async def _run_slot(slot, ctx, gate, on_trace=None):
        captured_slots.append(slot)
        t = _make_real_trace(num_nodes=3, tokens_per_node=2)
        t.id = slot.restore["calls"][0]["trace"]["id"]
        return vf.Episode(
            id=slot.id,
            task=vf.TraceTask(type="test", key="k0", data={}),
            traces=[t],
            reward=1.0,
        )

    worker = EnvWorker.__new__(EnvWorker)
    worker._build_task = lambda task_data: _make_task("k0")
    worker.env = SimpleNamespace(run_slot=_run_slot)
    worker._gate = None
    worker._slots = {}
    worker.frontend = SimpleNamespace(send_multipart=AsyncMock())

    fp = ForkPoint(restore_path=str(restore_path), depth=3)
    req = RunRequest(
        task_data={},
        client=EvalClientConfig(),
        model="test-model",
        sampling=SamplingConfig(),
        env_name="test_env",
        group_id="g1",
        fork_point=fp.model_dump(mode="json"),
    )
    set_save_root(tmp_path)
    try:
        resp = await worker._run(req, b"client-1", b"req-deep")
    finally:
        set_save_root(None)

    restored_info = captured_slots[0].restore["calls"][0]["trace"]["info"]
    assert FORK_POINTS_KEY not in restored_info
    assert restored_info[FORK_PREFIX_NODES_KEY] == 2
    assert restored_info["keep_me"] is True
    assert resp.head is not None
    assert resp.head["traces"][0]["info"][FORK_DEPTH_KEY] == 3
    assert resp.head["traces"][0]["trainable_tokens"] == 2

    # Missing restore_path on a prefix-replay fork must fail loudly instead of silently restarting fresh.
    missing_req = RunRequest(
        task_data={},
        client=EvalClientConfig(),
        model="test-model",
        sampling=SamplingConfig(),
        env_name="test_env",
        group_id="g1",
        fork_point=ForkPoint(restore_path=str(tmp_path / "nonexistent.restore"), depth=1).model_dump(mode="json"),
    )
    set_save_root(tmp_path)
    try:
        with pytest.raises(FileNotFoundError):
            await worker._run(missing_req, b"client-1", b"req-missing")
    finally:
        set_save_root(None)


def test_spill_fork_restores_isolates_malformed_entries(tmp_path):
    from prime_rl.env.worker import spill_fork_restores
    from prime_rl.utils.pathing import set_save_root

    trace = _make_real_trace(num_nodes=2, tokens_per_node=2)
    trace.info[FORK_POINTS_KEY] = [
        {"tag": 12345, "restore": {"id": "bad"}, "depth": "not-an-int"},
        {"tag": "ok", "restore": {"id": "t-ok", "nodes": [{}], "snapshots": [{"id": "s-ok"}]}},
    ]
    ep = vf.Episode(id="ep1", task=vf.TraceTask(type="test", key="k0", data={}), traces=[trace], reward=1.0)

    set_save_root(tmp_path)
    try:
        written = spill_fork_restores(ep)
    finally:
        set_save_root(None)

    assert len(written) == 1
    assert "restore" not in trace.info[FORK_POINTS_KEY][0]
    assert trace.info[FORK_POINTS_KEY][1]["restore_path"] == str(written[0])
    assert trace.info[FORK_POINTS_KEY][1]["snapshots"] == [{"id": "s-ok"}]


def test_pool_same_step_latest_candidate_wins_regardless_of_depth():
    pool = PrefixReplayPool({"env": 1.0}, seed=0)
    fp_old_deep = ForkPoint(snapshot={"id": "s-deep"}, restore_path="/tmp/deep.restore")
    fp_new_shallow = ForkPoint(snapshot={"id": "s-new"}, restore_path="/tmp/new.restore")

    pool.record_group(
        "env",
        _make_task("t1"),
        2,
        [
            _make_episode("env", "g1", 0.0, [fp_old_deep], fork_depth=2, ep_id="e1"),
            _make_episode("env", "g1", 1.0, [], fork_depth=2, ep_id="e2"),
        ],
        step=5,
        is_fork=True,
    )
    pool.record_group(
        "env",
        _make_task("t1"),
        2,
        [
            _make_episode("env", "g2", 0.0, [fp_new_shallow], fork_depth=0, ep_id="e3"),
            _make_episode("env", "g2", 1.0, [], fork_depth=0, ep_id="e4"),
        ],
        step=5,
        is_fork=False,
    )

    assert pool.drain_restore_paths() == ["/tmp/deep.restore"]
    picked = pool.sample_for_env("env", "g-out")
    assert picked is not None
    assert picked.fork_point.restore_path == "/tmp/new.restore"
    assert picked.fork_point.depth == 1


def test_tag_config_user_message_validation_and_pool_sampling():
    cfg_single = PrefixReplayTagConfig(ratio=0.1, user_message="Check your work again.")
    assert cfg_single.user_message == "Check your work again."

    cfg_list = PrefixReplayTagConfig(ratio=0.1, user_message=["Prompt A", "Prompt B"])
    assert cfg_list.user_message == ["Prompt A", "Prompt B"]

    with pytest.raises(ValidationError):
        PrefixReplayTagConfig(ratio=0.1, user_message="   ")
    with pytest.raises(ValidationError):
        PrefixReplayTagConfig(ratio=0.1, user_message=[])
    with pytest.raises(ValidationError):
        PrefixReplayTagConfig(ratio=0.1, user_message=["ok", ""])

    # Pool stamps fixed user_message onto dispatched ForkPoint.
    pool = PrefixReplayPool(
        {"env": {"end_of_rollout": PrefixReplayTagConfig(ratio=1.0, user_message="Check your work.")}},
        seed=0,
    )
    fp = ForkPoint(tag="end_of_rollout", restore_path="/tmp/eor.restore")
    pool.record_group(
        "env",
        _make_task("t1"),
        2,
        [
            _make_episode("env", "g1", 0.0, [fp], ep_id="e1"),
            _make_episode("env", "g1", 1.0, [], ep_id="e2"),
        ],
        step=1,
    )
    picked = pool.sample_for_env("env", "g-fork")
    assert picked is not None
    assert picked.fork_point.user_message == "Check your work."

    # List user_message samples uniformly across dispatches.
    pool_list = PrefixReplayPool(
        {"env": {"end_of_rollout": PrefixReplayTagConfig(ratio=1.0, user_message=["Prompt A", "Prompt B"])}},
        seed=42,
    )
    seen: set[str] = set()
    for i in range(20):
        pool_list.record_group(
            "env",
            _make_task(f"t-{i}"),
            2,
            [
                _make_episode(
                    "env", f"g-{i}", 0.0, [ForkPoint(tag="end_of_rollout", restore_path=f"/tmp/{i}.restore")]
                ),
                _make_episode("env", f"g-{i}", 1.0, []),
            ],
            step=1,
        )
        out = pool_list.sample_for_env("env", f"gf-{i}")
        assert out is not None and out.fork_point.user_message is not None
        seen.add(out.fork_point.user_message)
    assert seen == {"Prompt A", "Prompt B"}


@pytest.mark.asyncio
async def test_env_worker_injects_user_message_on_restore_and_message_only(tmp_path):
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.env import RunSlot

    from prime_rl.env.types import RunRequest
    from prime_rl.env.worker import EnvWorker, write_restores
    from prime_rl.utils.pathing import set_save_root

    # 1. Single-trace restore: user_message lands in checkpoint.session["resume_messages"]
    #    and checkpoint.session["info"] strips FORK_POINTS_KEY + stamps FORK_PREFIX_NODES_KEY.
    restore_dir = tmp_path / "prefix_replay"
    restore_dir.mkdir()
    (restore_file,) = write_restores(
        restore_dir,
        [
            (
                "parent-ep",
                {
                    "id": "parent-trace",
                    "nodes": [{"id": 0}, {"id": 1}],
                    "info": {FORK_POINTS_KEY: [{"tag": "end_of_rollout"}], "keep": True},
                    "checkpoints": [
                        {
                            "id": "ck-1",
                            "snapshots": {},
                            "session": {
                                "state": {},
                                "info": {FORK_POINTS_KEY: [{"tag": "old"}], "keep": True},
                                "rewrites": [0, 0],
                                "pins": [],
                                "decisions": [],
                                "gated": [],
                                "prepared": {},
                                "replays": {},
                            },
                        }
                    ],
                },
            )
        ],
    )
    assert restore_file is not None

    captured_slots: list[RunSlot] = []

    class _FakeEnv:
        def slots(self, task):
            return [RunSlot(task)]

        async def run_slot(self, slot, ctx, gate, on_trace=None):
            captured_slots.append(slot)
            trace = _make_real_trace(num_nodes=4, tokens_per_node=2)
            assert isinstance(slot.restore, dict)
            trace.id = slot.restore["id"]
            return vf.Episode(
                id=slot.id,
                task=vf.TraceTask(type="test", key="k0", data={}),
                traces=[trace],
                reward=1.0,
            )

    class _FakeFrontend:
        async def send_multipart(self, *args, **kwargs):
            return None

    worker = EnvWorker.__new__(EnvWorker)
    worker.env = _FakeEnv()
    worker._build_task = lambda data: vf.Task(vf.TaskData(idx=0, prompt="hi"))
    worker._gate = None
    worker._slots = {}
    worker._kept = {}
    worker.frontend = _FakeFrontend()

    req_restore = RunRequest(
        task_data={},
        client=EvalClientConfig(),
        model="test-model",
        sampling=SamplingConfig(),
        env_name="test_env",
        group_id="g1",
        fork_point=ForkPoint(
            tag="end_of_rollout",
            restore_path=str(restore_file),
            prefix_nodes=2,
            depth=1,
            user_message="Check your work again to make sure.",
        ).model_dump(mode="json"),
    )
    set_save_root(tmp_path)
    try:
        await worker._run(req_restore, b"client-1", b"req-eor")
    finally:
        set_save_root(None)

    restored_ckpt_session = captured_slots[0].restore["checkpoints"][0]["session"]
    assert restored_ckpt_session["resume_messages"] == [
        {"role": "user", "content": "Check your work again to make sure."}
    ]
    assert FORK_POINTS_KEY not in restored_ckpt_session["info"]
    assert restored_ckpt_session["info"][FORK_PREFIX_NODES_KEY] == 2


@pytest.mark.asyncio
async def test_worker_spills_pinned_checkpoint_fork_tag_and_late_cancel_unlinks(tmp_path):
    """Spills durable pinned `Checkpoint.session['fork_tag']` checkpoints directly from
    `trace.checkpoints` (matching verifiers#3529) and unlinks spilled `.restore` files
    when the request's discard callback runs (failed send or late cancel)."""
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.trace import Checkpoint, Snapshot, TimeSpan

    from prime_rl.env.types import RunRequest, TrainRequest
    from prime_rl.env.worker import EnvWorker, read_restore
    from prime_rl.utils.pathing import set_save_root

    async def _run_slot(slot, ctx, gate, on_trace=None):
        trace = _make_real_trace(num_nodes=3, tokens_per_node=2)
        trace.checkpoints.append(
            Checkpoint(
                id="ck-eor-1",
                node=2,
                session={"fork_tag": "end_of_rollout", "state": {}, "info": {}},
                snapshots={"workspace": Snapshot(id="snap-eor-1")},
                time=TimeSpan(start=1.0, end=2.0),
                captured=1.5,
                pinned=True,
            )
        )
        return vf.Episode(
            id="ep-eor",
            task=vf.TraceTask(type="test", key="k0", data={}),
            traces=[trace],
            reward=1.0,
        )

    worker = EnvWorker.__new__(EnvWorker)
    worker._build_task = lambda task_data: _make_task("k0")
    worker.env = SimpleNamespace(slots=lambda task: (SimpleNamespace(traces=[]),), run_slot=_run_slot)
    worker._gate = None
    worker._slots = {}
    worker._kept = {}
    worker.frontend = SimpleNamespace(send_multipart=AsyncMock())

    req = RunRequest(
        task_data={},
        client=EvalClientConfig(),
        model="test-model",
        sampling=SamplingConfig(),
        train=TrainRequest(algo={}),
        env_name="test_env",
        group_id="g-eor",
    )

    set_save_root(tmp_path)
    try:
        resp = await worker._run(req, b"client-1", b"req-eor-spill")
        assert resp.head is not None
        fps = extract_fork_points(resp.head["traces"][0]["info"])
        assert len(fps) == 1
        assert fps[0].tag == "end_of_rollout"
        assert fps[0].prefix_nodes == 3
        assert fps[0].restore_path is not None
        assert {s["id"] for s in fps[0].all_snapshots()} == {"snap-eor-1"}
        loaded = read_restore(fps[0].restore_path)
        assert loaded is not None
        _, point = loaded
        assert point["checkpoints"][0]["id"] == "ck-eor-1"

        # Simulating a failed send or late cancel invokes the combined discard callback in _kept.
        from pathlib import Path

        discard = worker._kept.pop(b"req-eor-spill")
        assert Path(fps[0].restore_path).exists()
        discard()
        assert not Path(fps[0].restore_path).exists()
    finally:
        set_save_root(None)


@pytest.mark.asyncio
async def test_failed_checkpoint_resume_does_not_mask_fresh_rollout(tmp_path):
    """When `req.restore` cannot be read, the worker restarts fresh and must NOT mask
    prefix nodes or stamp `FORK_DEPTH_KEY` on the newly generated rollout."""
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig

    from prime_rl.env.types import RunRequest
    from prime_rl.env.worker import EnvWorker
    from prime_rl.utils.pathing import set_save_root

    returned_trace = _make_real_trace(num_nodes=4, tokens_per_node=2)

    async def _run_slot(slot, ctx, gate, on_trace=None):
        return vf.Episode(
            id="ep-fresh",
            task=vf.TraceTask(type="test", key="k0", data={}),
            traces=[returned_trace],
            reward=1.0,
        )

    worker = EnvWorker.__new__(EnvWorker)
    worker._build_task = lambda task_data: _make_task("k0")
    worker.env = SimpleNamespace(slots=lambda task: (SimpleNamespace(traces=[]),), run_slot=_run_slot)
    worker._gate = None
    worker._slots = {}
    worker._kept = {}
    worker.frontend = SimpleNamespace(send_multipart=AsyncMock())

    req = RunRequest(
        task_data={},
        client=EvalClientConfig(),
        model="test-model",
        sampling=SamplingConfig(),
        env_name="test_env",
        group_id="g-resume",
        restore=str(tmp_path / "missing.restore"),
        fork_point=ForkPoint(tag="end_of_rollout", prefix_nodes=2, depth=1).model_dump(mode="json"),
    )
    set_save_root(tmp_path)
    try:
        await worker._run(req, b"client-1", b"req-missing-restore")
    finally:
        set_save_root(None)

    assert FORK_DEPTH_KEY not in returned_trace.info
    # None of the freshly generated nodes were masked out.
    assert all(node.loss_weights is None or all(w > 0 for w in node.loss_weights) for node in returned_trace.nodes)


def test_prepare_forked_trace_only_attaches_resume_messages_to_idle_checkpoints():
    from prime_rl.env.worker import _prepare_forked_trace

    trace_dict = {
        "id": "orig",
        "nodes": [{}, {}],
        "info": {},
        "checkpoints": [
            {"id": "ck-running", "session": {"info": {}, "live": {"program": {"pid": 42}}}},
            {"id": "ck-idle", "session": {"info": {}, "live": {"program": None}}},
            {"id": "ck-stateless", "session": {"info": {}}},
        ],
    }
    prepared, _, _ = _prepare_forked_trace(trace_dict, user_message="Check again.")
    ckpts = {c["id"]: c["session"] for c in prepared["checkpoints"]}
    assert "resume_messages" not in ckpts["ck-running"]
    assert ckpts["ck-idle"]["resume_messages"] == [{"role": "user", "content": "Check again."}]
    assert ckpts["ck-stateless"]["resume_messages"] == [{"role": "user", "content": "Check again."}]


def test_end_of_rollout_zero_ratio_enables_checkpoint_for_live_ramp():
    from prime_rl.utils.diff import diff_config

    env = {"taskset": {"id": "harbor"}}
    base = TrainConfig.model_validate(
        {"source": [{"env": env, "name": "s1", "prefix_replay": {"end_of_rollout": 0.0}}]}
    )
    ramped = TrainConfig.model_validate(
        {"source": [{"env": env, "name": "s1", "prefix_replay": {"end_of_rollout": 0.25}}]}
    )
    diff = diff_config(base, ramped)
    assert diff.frozen == []
    assert [c.path for c in diff.changes] == ["source[0].prefix_replay"]


def test_inherited_fork_tag_stripped_and_unrestorable_points_not_staged():
    from prime_rl.env.worker import _prepare_forked_trace

    trace_dict = {
        "id": "orig",
        "nodes": [{}, {}],
        "info": {},
        "checkpoints": [
            {"id": "ck-1", "session": {"info": {}, "fork_tag": "end_of_rollout"}},
        ],
    }
    prepared, _, _ = _prepare_forked_trace(trace_dict, user_message="Check again.")
    assert "fork_tag" not in prepared["checkpoints"][0]["session"]

    # Snapshot-only (unrestorable) fork points still register snapshots for GC, never get staged.
    seen: list[dict] = []
    pool = PrefixReplayPool({"env": 1.0}, seed=0, on_snapshots_seen=seen.extend)
    fp_unrestorable = ForkPoint(tag="end_of_rollout", snapshots=[{"id": "snap-gc-only"}])
    pool.record_group(
        "env",
        _make_task("k0"),
        2,
        [
            _make_episode("env", "g0", 1.0, [fp_unrestorable], ep_id="e0"),
            _make_episode("env", "g0", 0.0, [], ep_id="e1"),
        ],
    )
    assert [s["id"] for s in seen] == ["snap-gc-only"]
    assert pool.sample_for_env("env", "g-out") is None


def test_compaction_prefix_replay_tags_auto_enable_checkpoints(monkeypatch):
    from pydantic import BaseModel

    from prime_rl.configs.components.orchestrator import sources as sources_mod
    from prime_rl.utils.diff import diff_config

    class _FakeCheckpoint(BaseModel):
        end_of_rollout: bool = False
        pre_compaction: bool = False
        post_compaction: bool = False

    class _FakeAgent:
        def __init__(self, checkpoint, *, client=None):
            self.checkpoint = checkpoint
            self.client = client
            self.sampling = None

    by_env: dict[int, _FakeCheckpoint] = {}
    explicit_pre_false = False

    def _fake_agents(env_obj):
        ckpt = by_env.get(id(env_obj))
        if ckpt is None:
            ckpt = _FakeCheckpoint(pre_compaction=False) if explicit_pre_false else _FakeCheckpoint()
            if not explicit_pre_false:
                ckpt.model_fields_set.clear()
            by_env[id(env_obj)] = ckpt
        return {
            "policy": _FakeAgent(ckpt),
            "judge": _FakeAgent(_FakeCheckpoint(), client="external"),
        }

    monkeypatch.setattr(sources_mod, "agent_config_fields", _fake_agents)
    env = {"taskset": {"id": "harbor"}}
    base = TrainConfig.model_validate(
        {
            "source": [
                {
                    "env": env,
                    "name": "s1",
                    "prefix_replay": {"pre_compaction": 0.0, "post_compaction": 0.2},
                }
            ]
        }
    )
    base_ckpt = by_env[id(base.source[0].env)]
    assert base_ckpt.pre_compaction is True
    assert base_ckpt.post_compaction is True
    assert base_ckpt.end_of_rollout is False

    # Live ramp from 0.0 -> 0.3 produces no frozen checkpoint diff.
    ramped = TrainConfig.model_validate(
        {
            "source": [
                {
                    "env": env,
                    "name": "s1",
                    "prefix_replay": {"pre_compaction": 0.3, "post_compaction": 0.2},
                }
            ]
        }
    )
    diff = diff_config(base, ramped)
    assert diff.frozen == []
    assert [c.path for c in diff.changes] == ["source[0].prefix_replay"]

    # Explicit pre_compaction=False in model_fields_set is respected.
    explicit_pre_false = True
    explicit_cfg = TrainConfig.model_validate(
        {
            "source": [
                {
                    "env": env,
                    "name": "s2",
                    "prefix_replay": {"pre_compaction": 0.2, "post_compaction": 0.2},
                }
            ]
        }
    )
    explicit_ckpt = by_env[id(explicit_cfg.source[0].env)]
    assert explicit_ckpt.pre_compaction is False
    assert explicit_ckpt.post_compaction is True


def test_fork_point_all_snapshots_reads_restore_file_and_nested_episode_calls(tmp_path):
    """Box and tool snapshots referenced only by a .restore file (including nested
    EpisodeRestorePoint calls) are read strictly inside save_root() (never unconfined
    when save_root() is unset), materialized onto ForkPoint.snapshots by
    spill_fork_restores(), and then kept live by PrefixReplayPool.live_snapshot_ids()
    without disk access on the orchestrator."""
    from prime_rl.env.worker import spill_fork_restores, write_restores
    from prime_rl.utils.pathing import set_save_root

    run_dir = tmp_path / "run_a"
    outside_dir = tmp_path / "outside"
    restore_dir = run_dir / "prefix_replay"
    episode_point = {
        "episode_point": 1,
        "episode_id": "ep-1",
        "calls": [
            {
                "state": "finished",
                "trace": {
                    "id": "t-1",
                    "checkpoints": [
                        {
                            "id": "ck-1",
                            "snapshots": {
                                "workspace": {"id": "s-box"},
                                "browser": {"id": "s-tool"},
                            },
                        }
                    ],
                },
            }
        ],
    }
    (restore_path,) = write_restores(restore_dir, [("ep-1", episode_point)])
    (outside_path,) = write_restores(outside_dir, [("ep-out", episode_point)])
    assert restore_path is not None and outside_path is not None

    # Orchestrator case (save_root() unset): never reads arbitrary restore_path files from disk.
    set_save_root(None)
    fp = ForkPoint(tag="custom", restore_path=str(restore_path))
    fp_outside = ForkPoint(tag="custom", restore_path=str(outside_path))
    assert fp.all_snapshots() == []
    assert fp_outside.all_snapshots() == []

    # Worker case (save_root() set): reads confined paths inside run_dir and rejects outside paths.
    set_save_root(run_dir)
    try:
        assert {s["id"] for s in fp.all_snapshots()} == {"s-box", "s-tool"}
        assert fp_outside.all_snapshots() == []

        # spill_fork_restores materializes snapshots from confined pre-written restore_path entries.
        trace = _make_real_trace(num_nodes=2, tokens_per_node=2)
        emit_fork_point(trace, ForkPoint(tag="custom", restore_path=str(restore_path)))
        ep = vf.Episode(id="ep-enrich", task=vf.TraceTask(type="test", key="k0", data={}), traces=[trace], reward=1.0)
        spill_fork_restores(ep)
    finally:
        set_save_root(None)

    enriched = extract_fork_points(trace.info)[0]
    assert {s["id"] for s in enriched.snapshots} == {"s-box", "s-tool"}

    # Orchestrator keeps materialized snapshots live with save_root() unset (no filesystem reads).
    pool = PrefixReplayPool({"env": 1.0}, seed=0)
    pool.record_group(
        "env",
        _make_task("k0"),
        2,
        [
            _make_episode("env", "g0", 1.0, [enriched], ep_id="e0"),
            _make_episode("env", "g0", 0.0, [], ep_id="e1"),
        ],
    )
    assert pool.live_snapshot_ids() == {"s-box", "s-tool"}


def test_adopted_resumed_forked_group_excluded_from_state_dict_and_on_result_without_depth():
    """An adopted forked group tracked via adopt_in_use stays recognized as a fork in both
    TrainSource.state_dict() and TrainSource.on_result() even when traces lack FORK_DEPTH_KEY."""
    env = _make_mock_env(
        "test_env",
        [_make_task(f"k{i}") for i in range(4)],
        curriculum=CurriculumConfig(sampler=DifficultyPoolSamplerConfig()),
    )
    pool = PrefixReplayPool({"test_env": 1.0}, seed=0)
    source = TrainSource([env], prefix_replay=pool)
    sampler = source.curricula["test_env"].sampler
    sampler.task_pass_rates["k0"] = 0.25

    fp = ForkPoint(snapshot={"id": "s-adopted"}, restore_path="/tmp/adopted.restore")
    pool.adopt_in_use("g-adopted-fork", "test_env", env.tasks[0], 2, fp.model_dump(mode="json"))
    source.adopt_open_groups(
        {"g-adopted-fork": ("test_env", "k0", 2), "g-adopted-fresh": ("test_env", "k1", 2)},
        [],
    )

    # Checkpoint state_dict must exclude the adopted forked group while keeping the fresh group.
    assert source.state_dict()["open_groups"] == [("test_env", "k1", 2)]

    # Even if every trace in the adopted forked group lacks FORK_DEPTH_KEY (e.g. failed/restarted),
    # on_result must NOT contaminate DifficultyPoolSampler.
    failed_fork = [
        _make_episode("test_env", "g-adopted-fork", 1.0, [], fork_depth=0, ep_id="f1"),
        _make_episode("test_env", "g-adopted-fork", 1.0, [], fork_depth=0, ep_id="f2"),
    ]
    for ep in failed_fork:
        ep.task = TaskHead(type="test", key="k0")
    source.on_result(failed_fork)
    assert sampler.task_pass_rates["k0"] == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_checkpoint_resume_diverged_fresh_restart_does_not_mask(tmp_path):
    """When req.restore is readable but run_slot restarts fresh with a new trace ID,
    the fresh rollout must NOT be masked or stamped with FORK_DEPTH_KEY."""
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig

    from prime_rl.env.types import RunRequest
    from prime_rl.env.worker import EnvWorker, write_restores
    from prime_rl.utils.pathing import set_save_root

    restore_dir = tmp_path / "restores"
    (ckpt_path,) = write_restores(
        restore_dir,
        [("resumed-ep-id", {"id": "orig-resumed-trace", "nodes": [{}, {}]})],
    )
    assert ckpt_path is not None

    fresh_trace = _make_real_trace(num_nodes=4, tokens_per_node=2)
    fresh_trace.id = "brand-new-trace-id"

    async def _run_slot(slot, ctx, gate, on_trace=None):
        return vf.Episode(
            id=slot.id,
            task=vf.TraceTask(type="test", key="k0", data={}),
            traces=[fresh_trace],
            reward=1.0,
        )

    worker = EnvWorker.__new__(EnvWorker)
    worker._build_task = lambda task_data: _make_task("k0")
    worker.env = SimpleNamespace(run_slot=_run_slot)
    worker._gate = None
    worker._slots = {}
    worker._kept = {}
    worker.frontend = SimpleNamespace(send_multipart=AsyncMock())

    req = RunRequest(
        task_data={},
        client=EvalClientConfig(),
        model="test-model",
        sampling=SamplingConfig(),
        env_name="test_env",
        group_id="g-resume",
        restore=str(ckpt_path),
        fork_point=ForkPoint(tag="end_of_rollout", prefix_nodes=2, depth=2).model_dump(mode="json"),
    )
    set_save_root(tmp_path)
    try:
        resp = await worker._run(req, b"client-1", b"req-diverged-resume")
    finally:
        set_save_root(None)

    assert resp.head is not None
    assert FORK_DEPTH_KEY not in fresh_trace.info
    assert resp.head["traces"][0]["trainable_tokens"] == 8


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "saved_point",
    [
        {"episode_point": 1, "episode_id": "ep-fresh", "calls": [{"seat": "agent", "n": 0, "state": "fresh"}]},
        {"nodes": [{}, {}]},
    ],
    ids=["fresh_episode_point", "missing_trace_id"],
)
async def test_checkpoint_resume_without_trace_ids_does_not_mask_fresh_restart(tmp_path, saved_point):
    """When req.restore is readable but exposes no usable trace IDs (e.g. an episode saved
    in state='fresh' before its first turn, or a payload missing trace ids) and run_slot
    restarts fresh, the fresh rollout must NOT be masked or stamped with FORK_DEPTH_KEY."""
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig

    from prime_rl.env.types import RunRequest
    from prime_rl.env.worker import EnvWorker, write_restores
    from prime_rl.utils.pathing import set_save_root

    restore_dir = tmp_path / "restores"
    (ckpt_path,) = write_restores(restore_dir, [("resumed-ep-id", saved_point)])
    assert ckpt_path is not None

    fresh_trace = _make_real_trace(num_nodes=4, tokens_per_node=2)
    fresh_trace.id = "fresh-restart-trace-id"

    async def _run_slot(slot, ctx, gate, on_trace=None):
        return vf.Episode(
            id=slot.id,
            task=vf.TraceTask(type="test", key="k0", data={}),
            traces=[fresh_trace],
            reward=1.0,
        )

    worker = EnvWorker.__new__(EnvWorker)
    worker._build_task = lambda task_data: _make_task("k0")
    worker.env = SimpleNamespace(run_slot=_run_slot)
    worker._gate = None
    worker._slots = {}
    worker._kept = {}
    worker.frontend = SimpleNamespace(send_multipart=AsyncMock())

    req = RunRequest(
        task_data={},
        client=EvalClientConfig(),
        model="test-model",
        sampling=SamplingConfig(),
        env_name="test_env",
        group_id="g-resume",
        restore=str(ckpt_path),
        fork_point=ForkPoint(tag="end_of_rollout", prefix_nodes=2, depth=2).model_dump(mode="json"),
    )
    set_save_root(tmp_path)
    try:
        resp = await worker._run(req, b"client-1", b"req-no-ids-resume")
    finally:
        set_save_root(None)

    assert resp.head is not None
    assert FORK_DEPTH_KEY not in fresh_trace.info
    assert resp.head["traces"][0]["trainable_tokens"] == 8
