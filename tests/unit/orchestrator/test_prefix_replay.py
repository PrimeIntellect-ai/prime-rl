"""Unit tests for rollout prefix replay."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import verifiers.v1 as vf
from pydantic import ValidationError
from verifiers.v1.types import WeightVersionSpan

from prime_rl.configs.components.orchestrator import OrchestratorConfig, PrefixReplayConfig
from prime_rl.configs.components.orchestrator.curriculum import (
    CurriculumConfig,
    DifficultyPoolSamplerConfig,
)
from prime_rl.env.fork import (
    FORK_APPLIED_KEY,
    FORK_DEPTH_KEY,
    FORK_POINTS_KEY,
    ForkPoint,
    acknowledge_fork_point,
    current_fork_point,
    emit_fork_point,
    extract_fork_points,
    fork_point_scope,
    is_fork_point_acknowledged,
    mask_prefix_nodes,
)
from prime_rl.env.heads import EpisodeHead, TaskHead, TraceHead, _versions, trace_head
from prime_rl.orchestrator.prefix_replay import PrefixReplayPool
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.trajectories import UNVERSIONED, token_versions, trainable_token_layout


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


# ── Config tests ──────────────────────────────────────────────────────────────


def test_prefix_replay_config_defaults_and_bounds():
    cfg = PrefixReplayConfig()
    assert cfg.ratio == 0.0
    assert cfg.fork_tag is None
    assert cfg.max_age_steps == 1

    cfg2 = PrefixReplayConfig(ratio=0.25, fork_tag="post_compaction", max_age_steps=2)
    assert cfg2.ratio == 0.25
    assert cfg2.fork_tag == "post_compaction"
    assert cfg2.max_age_steps == 2

    with pytest.raises(ValidationError):
        PrefixReplayConfig(ratio=-0.1)
    with pytest.raises(ValidationError):
        PrefixReplayConfig(ratio=1.1)
    with pytest.raises(ValidationError):
        PrefixReplayConfig(max_age_steps=0)

    orch = OrchestratorConfig(renderer={"name": "default"})
    assert orch.prefix_replay.ratio == 0.0
    assert orch.prefix_replay.fork_tag is None
    assert orch.prefix_replay.max_age_steps == 1


# ── ForkPoint & loss masking tests ────────────────────────────────────────────


def test_emit_extract_and_context_scope():
    info: dict = {}
    fp = ForkPoint(
        messages=[{"role": "user", "content": "Are you sure? Check your work."}],
        tag="end_of_rollout",
        metadata={"turn": 5, "checkpoint_id": "ckpt-1"},
    )
    emit_fork_point(info, fp)
    parsed = extract_fork_points(info)
    assert len(parsed) == 1
    assert parsed[0] == fp

    assert current_fork_point() is None
    with fork_point_scope(fp):
        assert current_fork_point() == fp
    assert current_fork_point() is None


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

    # Before masking: all 4 nodes (12 tokens) are trainable and carry versions 5 & 6.
    assert trainable_token_layout(trace) == {0: [3, 3, 3, 3]}
    assert _versions(trace) == {5: 6, 6: 6}

    # Mask the first 2 nodes (prefix).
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

    # Only the 2 post-fork nodes contribute trainable tokens and policy versions.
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
    # Post-fork subagent trace is untouched.
    assert np.all(sub_trace.nodes[0].mask)
    assert sub_trace.nodes[0].sampled is True


# ── PrefixReplayPool selection & lifecycle tests ──────────────────────────────


def test_pool_disabled_stages_nothing_and_retires_resources():
    seen: list[dict] = []
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=0.0), on_snapshots_seen=seen.extend)
    fp = ForkPoint(snapshot={"id": "s1"}, restore_path="/tmp/r1.restore")
    group = [
        _make_episode("env", "g1", 0.0, [fp], ep_id="e1"),
        _make_episode("env", "g1", 1.0, [], ep_id="e2"),
    ]
    pool.record_group("env", _make_task("t1"), 2, group)
    retired = pool.advance_step(next_step=1)
    assert pool.sample_for_env("env", "g", step=1) is None
    assert pool.metrics() == {}
    assert [s["id"] for s in seen] == ["s1"]
    assert pool.live_snapshot_ids() == set()
    assert retired == ["/tmp/r1.restore"]


def test_pool_skips_uniform_positive_and_enforces_max_fork_depth():
    seen: list[dict] = []
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=1.0), on_snapshots_seen=seen.extend)

    # All-1 (uniform positive) group -> skipped, snapshot not held live.
    fp_one = ForkPoint(snapshot={"id": "s_all1"}, restore_path="/tmp/all1.restore")
    pool.record_group(
        "env",
        _make_task("t_all1"),
        2,
        [
            _make_episode("env", "g1", 1.0, [fp_one], ep_id="e1"),
            _make_episode("env", "g1", 1.0, [], ep_id="e2"),
        ],
    )

    # Forked group -> skipped (no recursive forking).
    fp_d1 = ForkPoint(snapshot={"id": "s_d1"}, restore_path="/tmp/d1.restore")
    pool.record_group(
        "env",
        _make_task("t_d1"),
        2,
        [
            _make_episode("env", "g2", 0.0, [fp_d1], fork_depth=1, ep_id="e3"),
            _make_episode("env", "g2", 1.0, [], fork_depth=1, ep_id="e4"),
        ],
        is_fork=True,
    )

    retired = pool.advance_step(next_step=1)
    assert pool.sample_for_env("env", "g", step=1) is None
    assert {s["id"] for s in seen} == {"s_all1", "s_d1"}
    assert pool.live_snapshot_ids() == set()
    assert retired == ["/tmp/all1.restore", "/tmp/d1.restore"]


def test_pool_handles_arbitrary_reward_scales_via_empirical_variance():
    """Groups with rewards outside [0, 1] (e.g. [2.0, 8.0]) are staged by variance, not dropped."""
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=1.0), seed=0)
    fp_high_scale = ForkPoint(snapshot={"id": "s_big"})
    pool.record_group(
        "env",
        _make_task("big_scale"),
        2,
        [
            _make_episode("env", "g1", 2.0, [fp_high_scale], ep_id="e1"),
            _make_episode("env", "g1", 8.0, [], ep_id="e2"),
        ],
    )
    pool.advance_step(next_step=1)
    picked = pool.sample_for_env("env", "g-out", step=1)
    assert picked is not None
    assert picked.task.key == "big_scale"


def test_pool_prioritizes_mixed_and_backfills_from_all_zero_without_replacement():
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=1.0), seed=0)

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

    # Not eligible within the same step (step 0).
    assert pool.sample_for_env("env", "same-step", step=0) is None

    # Step 0 -> 1: all 3 staged candidates become eligible.
    assert pool.advance_step(next_step=1) == []
    assert pool.metrics()["prefix_replay/candidates"] == 3.0

    # First draw always picks the mixed group; second draw backfills from all-0.
    first = pool.sample_for_env("env", "g-0", step=1)
    second = pool.sample_for_env("env", "g-1", step=1)
    assert first is not None and first.task.key == "mixed"
    assert second is not None and second.task.key in {"z1", "z2"}

    # Advancing to step 2 expires the unpicked all-0 group and reports metrics from step 1.
    retired = pool.advance_step(next_step=2)
    kept_zero = second.fork_point.restore_path
    assert retired == sorted({"/tmp/s_z1.restore", "/tmp/s_z2.restore"} - {kept_zero})
    assert pool.metrics()["prefix_replay/dispatched"] == 2.0
    assert pool.metrics()["prefix_replay/backfilled"] == 1.0


def test_pool_deduplicates_per_step_and_filters_by_tag():
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=1.0, fork_tag="post_compaction"), seed=0)

    # Same example key twice in step 0: r=0.25 (var=0.1875) vs r=0.5 (var=0.25).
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
        [
            _make_episode("env", "g2", 1.0, [fp_high], ep_id="e5"),
            _make_episode("env", "g2", 0.0, [], ep_id="e6"),
        ],
    )

    retired = pool.advance_step(next_step=1)
    assert retired == ["/tmp/low.restore", "/tmp/wrong.restore"]
    assert pool.live_snapshot_ids() == {"s_high"}

    chosen = pool.sample_for_env("env", "g-tag", step=1)
    assert chosen is not None
    assert chosen.fork_point.snapshot == {"id": "s_high"}
    assert pool.sample_for_env("env", "g-none", step=1) is None


def test_pool_samples_uniformly_including_succeeded_rollouts():
    """In mixed groups, both succeeded and failed rollouts with fork points can be selected."""
    picked_tags: set[str] = set()
    for seed in range(20):
        pool = PrefixReplayPool(PrefixReplayConfig(ratio=1.0), seed=seed)
        fp_pass = ForkPoint(metadata={"outcome": "pass"})
        fp_fail = ForkPoint(metadata={"outcome": "fail"})
        pool.record_group(
            "env",
            _make_task("t1"),
            2,
            [
                _make_episode("env", "g1", 1.0, [fp_pass], ep_id="e1"),
                _make_episode("env", "g1", 0.0, [fp_fail], ep_id="e2"),
            ],
        )
        pool.advance_step(next_step=1)
        chosen = pool.sample_for_env("env", "g-pick", step=1)
        assert chosen is not None
        picked_tags.add(chosen.fork_point.metadata["outcome"])
    assert picked_tags == {"pass", "fail"}


def test_pool_step_aging_and_max_age_steps():
    """Candidates stay live up to max_age_steps and expire once older."""
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=1.0, max_age_steps=2), seed=0)
    fp = ForkPoint(snapshot={"id": "s1"}, restore_path="/tmp/s1.restore")
    pool.record_group(
        "env",
        _make_task("t1"),
        2,
        [_make_episode("env", "g1", 1.0, [fp], ep_id="e1"), _make_episode("env", "g1", 0.0, [], ep_id="e2")],
    )

    # Step 1 (age 1) and step 2 (age 2): still live.
    assert pool.advance_step(next_step=1) == []
    assert pool.live_snapshot_ids() == {"s1"}
    assert pool.advance_step(next_step=2) == []
    assert pool.live_snapshot_ids() == {"s1"}

    # Step 3 (age 3 > 2): evicted!
    assert pool.advance_step(next_step=3) == ["/tmp/s1.restore"]
    assert pool.live_snapshot_ids() == set()
    assert pool.sample_for_env("env", "g-late", step=3) is None


def test_pool_protects_shared_restore_paths_until_release():
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=1.0), seed=0)
    # Two fork points in the same rollout share restore_path="/tmp/shared.restore"
    # but have distinct snapshots ("s_old" vs "s_new").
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
    assert pool.advance_step(next_step=1) == []

    # Picking the candidate selects fp_new (last matching) and stops holding s_old,
    # while shared restore_path stays live until g-fork closes.
    picked = pool.sample_for_env("env", "g-fork", step=1)
    assert picked is not None
    assert picked.fork_point.snapshot == {"id": "s_new"}
    assert pool.live_snapshot_ids() == {"s_new"}
    assert pool.drain_restore_paths() == []

    # Once the forked group finishes, the shared restore_path and picked snapshot are released.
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

    pool = PrefixReplayPool(PrefixReplayConfig(ratio=1.0), seed=0)
    source = TrainSource([env_a, env_b], prefix_replay=pool)

    # Step 0: only env_a emits a fork point.
    fp = ForkPoint(
        messages=[{"role": "user", "content": "Are you sure?"}],
        snapshot={"id": "snap-a"},
        restore_path="/tmp/snap-a.restore",
    )
    pool.record_group(
        "env_a",
        env_a.tasks[0],
        2,
        [_make_episode("env_a", "g0", 1.0, [fp], ep_id="e1"), _make_episode("env_a", "g0", 0.0, [], ep_id="e2")],
    )
    pool.advance_step(next_step=1)

    # Draw 10 tasks in step 1: env_b MUST still be drawn with ~50% weight (never starved by env_a's fork),
    # and exactly 1 draw from env_a consumes the fork point!
    draws = [source.next_task(step=1) for _ in range(10)]
    env_names = [req.env_name for req in draws]
    assert "env_b" in env_names
    forked = [req for req in draws if req.fork_point is not None]
    assert len(forked) == 1
    assert forked[0].env_name == "env_a"
    assert forked[0].task.key == "a0"
    assert forked[0].fork_point["restore_path"] == "/tmp/snap-a.restore"

    # Standard checkpoint state_dict excludes forked open groups (they didn't consume a sampler draw).
    saved_open = source.state_dict()["open_groups"]
    assert len(saved_open) == 9

    # Closing the forked group releases its snapshot & restore path.
    source.close_groups([forked[0].group_id])
    assert pool.live_snapshot_ids() == set()
    assert pool.drain_restore_paths() == ["/tmp/snap-a.restore"]

    # Advancing to step 2 snapshots dispatched metrics.
    pool.advance_step(next_step=2)
    assert source.metrics()["prefix_replay/dispatched"] == 1.0


def test_forked_groups_do_not_contaminate_difficulty_pool_sampler():
    env = _make_mock_env(
        "test_env",
        [_make_task(f"k{i}") for i in range(4)],
        curriculum=CurriculumConfig(sampler=DifficultyPoolSamplerConfig()),
    )

    pool = PrefixReplayPool(PrefixReplayConfig(ratio=1.0), seed=0)
    source = TrainSource([env], prefix_replay=pool)
    sampler = source.curricula["test_env"].sampler

    # Step 0: fresh group scores 0.5 -> recorded in sampler rewards.
    req0 = source.next_task(step=0)
    fp = ForkPoint(messages=[{"role": "user", "content": "Check your work."}])
    fresh_group = [
        _make_episode("test_env", req0.group_id, 1.0, [fp], ep_id="e1"),
        _make_episode("test_env", req0.group_id, 0.0, [], ep_id="e2"),
    ]
    for ep in fresh_group:
        ep.task = TaskHead(type="test", key=req0.task.key)
    source.on_result(fresh_group)
    source.close_groups([req0.group_id])
    assert sampler.task_rewards[req0.task.key] == pytest.approx(0.5)

    # Step 1: forked group of the same task scores 1.0 -> must NOT overwrite sampler difficulty.
    pool.advance_step(next_step=1)
    fork_req = source.next_task(step=1)
    assert fork_req.fork_point is not None
    assert fork_req.task.key == req0.task.key

    forked_group = [
        _make_episode("test_env", fork_req.group_id, 1.0, [], fork_depth=1, ep_id="e3"),
        _make_episode("test_env", fork_req.group_id, 1.0, [], fork_depth=1, ep_id="e4"),
    ]
    for ep in forked_group:
        ep.task = TaskHead(type="test", key=fork_req.task.key)
    source.on_result(forked_group)
    assert sampler.task_rewards[req0.task.key] == pytest.approx(0.5)


def test_adopted_resumed_groups_respect_fork_depth_and_stage_or_cleanup():
    env = _make_mock_env(
        "test_env",
        [_make_task(f"k{i}") for i in range(4)],
        curriculum=CurriculumConfig(sampler=DifficultyPoolSamplerConfig()),
    )

    seen: list[dict] = []
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=1.0), seed=0, on_snapshots_seen=seen.extend)
    source = TrainSource([env], prefix_replay=pool)
    sampler = source.curricula["test_env"].sampler
    sampler.task_rewards["k0"] = 0.25

    # Simulate rollout-checkpoint resume: open_groups adopted without _group_meta.
    source.adopt_open_groups({"g-resumed-fork": ("test_env", "k0", 2), "g-resumed-fresh": ("test_env", "k1", 2)}, [])

    # 1. Adopted forked group finishes with reward 1.0 -> must NOT overwrite k0's sampler reward,
    #    and must register its emitted snapshot without holding it live.
    fp_fork = ForkPoint(snapshot={"id": "s-resumed-fork"})
    resumed_fork = [
        _make_episode("test_env", "g-resumed-fork", 1.0, [fp_fork], fork_depth=1, ep_id="rf1"),
        _make_episode("test_env", "g-resumed-fork", 1.0, [], fork_depth=1, ep_id="rf2"),
    ]
    for ep in resumed_fork:
        ep.task = TaskHead(type="test", key="k0")
    source.on_result(resumed_fork)
    assert sampler.task_rewards["k0"] == pytest.approx(0.25)

    # 2. Adopted fresh group finishes with mixed rewards -> stages fork point for next step.
    fp_fresh = ForkPoint(snapshot={"id": "s-resumed-fresh"})
    resumed_fresh = [
        _make_episode("test_env", "g-resumed-fresh", 1.0, [fp_fresh], ep_id="rf3"),
        _make_episode("test_env", "g-resumed-fresh", 0.0, [], ep_id="rf4"),
    ]
    for ep in resumed_fresh:
        ep.task = TaskHead(type="test", key="k1")
    source.on_result(resumed_fresh)

    pool.advance_step(next_step=1)
    assert {s["id"] for s in seen} == {"s-resumed-fork", "s-resumed-fresh"}
    assert pool.live_snapshot_ids() == {"s-resumed-fresh"}

    picked = pool.sample_for_env("test_env", "g-picked", step=1)
    assert picked is not None
    assert picked.task.key == "k1"
    assert picked.fork_point.snapshot == {"id": "s-resumed-fresh"}


# ── Worker & acknowledgement tests ────────────────────────────────────────────


def test_fork_point_acknowledgement_scope():
    assert not is_fork_point_acknowledged()
    fp = ForkPoint(messages=[{"role": "user", "content": "hi"}], prefix_nodes=1)
    with fork_point_scope(fp):
        assert not is_fork_point_acknowledged()
        acknowledge_fork_point()
        assert is_fork_point_acknowledged()
    assert not is_fork_point_acknowledged()


@pytest.mark.asyncio
async def test_fork_point_acknowledgement_propagates_from_child_tasks_and_threads():
    fp = ForkPoint(messages=[{"role": "user", "content": "hi"}], prefix_nodes=1)

    with fork_point_scope(fp):

        async def _child_task() -> None:
            acknowledge_fork_point()

        await asyncio.create_task(_child_task())
        assert is_fork_point_acknowledged()
    assert not is_fork_point_acknowledged()

    with fork_point_scope(fp):
        await asyncio.to_thread(acknowledge_fork_point)
        assert is_fork_point_acknowledged()
    assert not is_fork_point_acknowledged()


@pytest.mark.asyncio
async def test_worker_requires_fork_acknowledgement_without_restore():
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig

    from prime_rl.env.types import RunRequest
    from prime_rl.env.worker import EnvWorker

    async def _run_with_mode(mode: str) -> vf.Episode:
        trace = _make_real_trace(num_nodes=2, tokens_per_node=2)
        ep = vf.Episode(
            id="ep-1",
            task=vf.TraceTask(type="test", key="k0", data={}),
            traces=[trace],
            reward=1.0,
        )
        dummy_slot = SimpleNamespace(traces=[])

        async def _run_slot(slot, ctx, gate, on_trace=None):
            if mode == "ack_fn":
                acknowledge_fork_point()
            elif mode == "ack_info":
                ep.traces[0].info[FORK_APPLIED_KEY] = True
            return ep

        worker = EnvWorker.__new__(EnvWorker)
        worker._build_task = lambda task_data: _make_task("k0")
        worker.env = SimpleNamespace(slots=lambda task: (dummy_slot,), run_slot=_run_slot)
        worker._gate = None
        worker._slots = {}
        worker.frontend = SimpleNamespace(send_multipart=AsyncMock())

        fp = ForkPoint(messages=[{"role": "user", "content": "check"}], prefix_nodes=1, tag="reflection")
        req = RunRequest(
            task_data={},
            client=EvalClientConfig(),
            model="test-model",
            sampling=SamplingConfig(),
            env_name="test_env",
            group_id="g1",
            fork_point=fp.model_dump(mode="json"),
        )
        await worker._run(req, b"client-1", b"req-1")
        return ep

    ep_unack = await _run_with_mode("none")
    assert FORK_DEPTH_KEY not in ep_unack.traces[0].info
    assert np.all(ep_unack.traces[0].nodes[0].mask)
    assert ep_unack.traces[0].nodes[0].sampled is True

    ep_ack_fn = await _run_with_mode("ack_fn")
    assert ep_ack_fn.traces[0].info[FORK_DEPTH_KEY] == 1
    assert not np.any(ep_ack_fn.traces[0].nodes[0].mask)
    assert ep_ack_fn.traces[0].nodes[0].sampled is False
    assert np.all(ep_ack_fn.traces[0].nodes[1].mask)

    ep_ack_info = await _run_with_mode("ack_info")
    assert ep_ack_info.traces[0].info[FORK_DEPTH_KEY] == 1
    assert not np.any(ep_ack_info.traces[0].nodes[0].mask)
    assert ep_ack_info.traces[0].nodes[0].sampled is False
    assert np.all(ep_ack_info.traces[0].nodes[1].mask)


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
    # Running trace had 2 prefix nodes + 1 new node -> 2 trainable tokens left; finished trace fully masked.
    assert resp.head is not None
    assert resp.head["traces"][0]["info"][FORK_DEPTH_KEY] == 1
    assert resp.head["traces"][0]["trainable_tokens"] == 2
    assert resp.head["traces"][1]["trainable_tokens"] == 0

    # If run_slot restarted fresh on retry/divergence (restored trace IDs absent), do not stamp fork depth.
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


# ── File confinement & SnapshotLedger single-owner tests ──────────────────────


def test_cleanup_prefix_replay_files_confines_restore_paths(tmp_path):
    from prime_rl.orchestrator.orchestrator import Orchestrator

    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    inside = out_dir / "ep.restore"
    inside.write_text("ok")

    outside = tmp_path / "outside.restore"
    outside.write_text("do-not-delete")

    escape_link = out_dir / "escape.restore"
    escape_link.symlink_to(outside)

    orch = Orchestrator.__new__(Orchestrator)
    orch.config = SimpleNamespace(output_dir=out_dir)

    orch.cleanup_prefix_replay_files([str(inside), str(outside), str(escape_link)])

    assert not inside.exists()
    assert outside.exists()
    assert escape_link.exists()


@pytest.mark.asyncio
async def test_snapshot_ledger_single_owner_protects_live_and_sweeps_retired_and_crashed(tmp_path):
    from prime_rl.orchestrator.ckpt import SnapshotLedger

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    ledger = SnapshotLedger(ckpt_dir / "snapshots.json")

    pool = PrefixReplayPool(
        PrefixReplayConfig(ratio=1.0),
        seed=0,
        on_snapshots_seen=ledger.orphan,
    )
    fp_live = ForkPoint(snapshot={"id": "s-live"})
    fp_discarded = ForkPoint(snapshot={"id": "s-discarded"})

    # Mixed group -> staged; all-1 group -> immediately retired.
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

    # Sweep with live held_ids deletes s-discarded while preserving s-live in orphans.
    deleted_ids: list[str] = []

    async def _discard(snaps: list[dict]) -> list[str]:
        ids = [s["id"] for s in snaps]
        deleted_ids.extend(ids)
        return ids

    n = await ledger.sweep(ckpt_dir, _discard, held_ids=pool.live_snapshot_ids())
    assert n == 1
    assert deleted_ids == ["s-discarded"]
    assert [s["id"] for s in ledger.orphans] == ["s-live"]

    # Advance step snapshots the emitted count metric and keeps s-live alive for step 1.
    pool.advance_step(next_step=1)
    assert pool.metrics()["prefix_replay/snapshots_emitted"] == 2.0
    assert pool.live_snapshot_ids() == {"s-live"}

    # Simulate crash + resume: reloaded ledger with empty held_ids sweeps s-live.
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
        # Simulate a new prefix-replay snapshot arriving while discard() is awaiting.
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

    # Step 1 directory does not exist -> gone, but s-held-from-gone is pinned via held_ids.
    n = await ledger.sweep(ckpt_dir, _discard, held_ids={"s-held-from-gone"})
    assert n == 1
    assert deleted == ["s-gone"]
    assert 1 not in ledger.steps
    assert [s["id"] for s in ledger.orphans] == ["s-held-from-gone"]

    # Once held_ids releases it, the next sweep deletes it cleanly.
    deleted.clear()
    n2 = await ledger.sweep(ckpt_dir, _discard, held_ids=set())
    assert n2 == 1
    assert deleted == ["s-held-from-gone"]
    assert ledger.orphans == []


@pytest.mark.asyncio
async def test_worker_checkpoint_resume_of_forked_episode_preserves_identity_and_post_fork_tokens(tmp_path):
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig

    from prime_rl.env.types import RunRequest
    from prime_rl.env.worker import EnvWorker, write_restores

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

    fp = ForkPoint(restore_path="/unused/parent.restore")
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
    from prime_rl.utils.pathing import set_save_root

    set_save_root(tmp_path)
    try:
        resp = await worker._run(req, b"client-1", b"req-resume")
    finally:
        set_save_root(None)

    assert captured_slots[0].id == "resumed-ep-id"
    assert captured_slots[0].restore["id"] == "resumed-trace-id"
    assert resp.head is not None
    # Post-fork pre-checkpoint tokens were NOT re-masked, while fork depth stays stamped.
    assert resp.head["traces"][0]["trainable_tokens"] == 6
    assert resp.head["traces"][0]["info"][FORK_DEPTH_KEY] == 1


def test_adopt_in_use_protects_resumed_fork_snapshots_until_group_closes():
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=0.5))
    fp = ForkPoint(snapshot={"id": "s-adopted"}, restore_path="/tmp/adopted.restore")
    pool.adopt_in_use("g-adopted", "test_env", _make_task("k0"), 4, fp.model_dump(mode="json"))

    assert pool.live_snapshot_ids() == {"s-adopted"}
    pool.release_groups(["g-adopted"])
    assert pool.live_snapshot_ids() == set()
    assert pool.drain_restore_paths() == ["/tmp/adopted.restore"]
