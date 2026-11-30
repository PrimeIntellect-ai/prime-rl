"""Unit tests for rollout prefix replay."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import verifiers.v1 as vf
from pydantic import ValidationError

from prime_rl.configs.orchestrator import (
    CurriculumConfig,
    DifficultyPoolSamplerConfig,
    OrchestratorConfig,
    PrefixReplayConfig,
)
from prime_rl.env.fork import (
    FORK_DEPTH_KEY,
    FORK_POINTS_KEY,
    ForkPoint,
    current_fork_point,
    emit_fork_point,
    extract_fork_points,
    fork_point_scope,
    mask_prefix_nodes,
)
from prime_rl.env.heads import EpisodeHead, TaskHead, TraceHead, trace_head
from prime_rl.orchestrator.prefix_replay import PrefixReplayPool
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.trajectories import trainable_token_layout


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

    cfg2 = PrefixReplayConfig(ratio=0.25, fork_tag="post_compaction")
    assert cfg2.ratio == 0.25
    assert cfg2.fork_tag == "post_compaction"

    with pytest.raises(ValidationError):
        PrefixReplayConfig(ratio=-0.1)
    with pytest.raises(ValidationError):
        PrefixReplayConfig(ratio=1.1)

    orch = OrchestratorConfig(renderer={"name": "default"})
    assert orch.prefix_replay.ratio == 0.0
    assert orch.prefix_replay.fork_tag is None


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


def test_trace_head_preserves_fork_points_and_depth():
    trace = _make_real_trace(num_nodes=2, tokens_per_node=3)
    fp = ForkPoint(snapshot={"id": "snap-1"}, tag="post_compaction")
    emit_fork_point(trace, fp)
    trace.info[FORK_DEPTH_KEY] = 1

    head = trace_head(trace)
    assert extract_fork_points(head.info) == [fp]
    assert head.info[FORK_DEPTH_KEY] == 1


def test_mask_prefix_nodes_zeros_only_prefix_tokens():
    trace = _make_real_trace(num_nodes=4, tokens_per_node=3)
    ep = vf.Episode(id="ep-1", task=vf.TraceTask(type="test", key="k1", data={}), traces=[trace], ok=True)

    # Before masking: all 4 nodes (12 tokens) are trainable.
    assert trainable_token_layout(trace) == {0: [3, 3, 3, 3]}

    # Mask the first 2 nodes (prefix).
    mask_prefix_nodes(ep, prefix_nodes=2)

    assert not np.any(trace.nodes[0].mask)
    assert not np.any(trace.nodes[1].mask)
    assert trace.nodes[0].sampled is False
    assert trace.nodes[1].sampled is False

    assert np.all(trace.nodes[2].mask)
    assert np.all(trace.nodes[3].mask)
    assert trace.nodes[2].sampled is True
    assert trace.nodes[3].sampled is True

    # Only the 2 post-fork nodes contribute trainable tokens.
    assert trainable_token_layout(trace) == {0: [3, 3]}


# ── PrefixReplayPool selection & GC tests ─────────────────────────────────────


def test_pool_disabled_stages_nothing_and_cleans_up_snapshots():
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=0.0))
    fp = ForkPoint(snapshot={"id": "s1"}, restore_path="/tmp/r1.restore")
    group = [
        _make_episode("env", "g1", 0.0, [fp], ep_id="e1"),
        _make_episode("env", "g1", 1.0, [], ep_id="e2"),
    ]
    pool.record_group("env", _make_task("t1"), 2, group)
    cleanup = pool.advance_step(step=1, num_groups=4)
    assert pool.pop_next() is None
    assert pool.metrics() == {}
    assert len(cleanup) == 1
    assert cleanup[0].snapshots == [{"id": "s1"}]
    assert cleanup[0].restore_paths == ["/tmp/r1.restore"]


def test_pool_skips_all_one_and_enforces_max_fork_depth():
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=0.5))

    # All-1 group -> skipped, snapshot queued for cleanup.
    fp_one = ForkPoint(snapshot={"id": "s_all1"})
    pool.record_group(
        "env",
        _make_task("t_all1"),
        2,
        [
            _make_episode("env", "g1", 1.0, [fp_one], ep_id="e1"),
            _make_episode("env", "g1", 1.0, [], ep_id="e2"),
        ],
    )

    # Forked group -> skipped (no recursive forking), snapshot cleaned up.
    fp_d1 = ForkPoint(snapshot={"id": "s_d1"})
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

    cleanup = pool.advance_step(step=1, num_groups=4)
    assert pool.pop_next() is None
    snap_ids = {s["id"] for item in cleanup for s in item.snapshots}
    assert snap_ids == {"s_all1", "s_d1"}


def test_pool_prioritizes_mixed_and_backfills_from_all_zero():
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=0.5), seed=0)

    # 1 mixed group (r = 0.5) and 2 all-0 groups.
    fp_m = ForkPoint(snapshot={"id": "s_m"})
    fp_z1 = ForkPoint(snapshot={"id": "s_z1"})
    fp_z2 = ForkPoint(snapshot={"id": "s_z2"})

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

    # num_groups = 4, ratio = 0.5 -> K = 2: 1 mixed + 1 all-zero backfill, 1 all-zero pruned.
    cleanup = pool.advance_step(step=1, num_groups=4)
    selected = []
    while (f := pool.pop_next()) is not None:
        selected.append(f)

    assert len(selected) == 2
    assert selected[0].task.key == "mixed"
    assert selected[0].from_backfill is False
    assert selected[1].task.key in {"z1", "z2"}
    assert selected[1].from_backfill is True

    # Exactly the unselected all-0 group's snapshot was pruned.
    pruned_ids = {s["id"] for item in cleanup for s in item.snapshots}
    kept_zero = selected[1].fork_point.snapshot["id"]
    assert pruned_ids == ({"s_z1", "s_z2"} - {kept_zero})


def test_pool_deduplicates_per_example_and_filters_by_tag():
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=1.0, fork_tag="post_compaction"), seed=0)

    # Same example key twice: one with r=0.25 (var=0.1875), one with r=0.5 (var=0.25).
    fp_low = ForkPoint(tag="post_compaction", snapshot={"id": "s_low"})
    fp_high = ForkPoint(tag="post_compaction", snapshot={"id": "s_high"})
    fp_wrong_tag = ForkPoint(tag="end_of_rollout", snapshot={"id": "s_wrong"})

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

    cleanup = pool.advance_step(step=1, num_groups=4)
    chosen = pool.pop_next()
    assert chosen is not None
    assert chosen.fork_point.snapshot == {"id": "s_high"}
    assert pool.pop_next() is None

    pruned_ids = {s["id"] for item in cleanup for s in item.snapshots}
    assert pruned_ids == {"s_low", "s_wrong"}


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
        pool.advance_step(step=1, num_groups=1)
        chosen = pool.pop_next()
        assert chosen is not None
        picked_tags.add(chosen.fork_point.metadata["outcome"])
    assert picked_tags == {"pass", "fail"}


def test_pool_checkpoint_gc_lifecycle():
    """Selected snapshot stays live until group closes; un-dispatched expires on next step."""
    pool = PrefixReplayPool(PrefixReplayConfig(ratio=1.0), seed=0)
    fp1 = ForkPoint(snapshot={"id": "s1"}, restore_path="/tmp/s1.restore")
    fp2 = ForkPoint(snapshot={"id": "s2"}, restore_path="/tmp/s2.restore")

    pool.record_group(
        "env",
        _make_task("t1"),
        2,
        [_make_episode("env", "g1", 1.0, [fp1], ep_id="e1"), _make_episode("env", "g1", 0.0, [], ep_id="e2")],
    )
    pool.record_group(
        "env",
        _make_task("t2"),
        2,
        [_make_episode("env", "g2", 1.0, [fp2], ep_id="e3"), _make_episode("env", "g2", 0.0, [], ep_id="e4")],
    )

    # Both selected for step 1; nothing pruned yet.
    assert pool.advance_step(step=1, num_groups=2) == []

    # Dispatch only the first one; leave the second one queued.
    first = pool.pop_next()
    assert first is not None
    pool.mark_dispatched("fork-gid-1", first)
    first_snap_id = first.fork_point.snapshot["id"]
    other_snap_id = "s2" if first_snap_id == "s1" else "s1"

    # Advancing to step 2 expires the un-dispatched second fork, while first stays in_use!
    expired_cleanup = pool.advance_step(step=2, num_groups=2)
    assert {s["id"] for item in expired_cleanup for s in item.snapshots} == {other_snap_id}

    # Closing fork-gid-1 finally releases the first snapshot.
    released_cleanup = pool.release_groups(["fork-gid-1"])
    assert {s["id"] for item in released_cleanup for s in item.snapshots} == {first_snap_id}


# ── TrainSource integration test ──────────────────────────────────────────────


def test_train_source_dispatches_forked_groups_then_backfills_fresh():
    tasks = [_make_task(f"k{i}") for i in range(4)]
    env = MagicMock()
    env.name = "test_env"
    env.tasks = tasks
    env.num_tasks = len(tasks)
    env.config = SimpleNamespace(
        ratio=1.0,
        group_size=2,
        curriculum=CurriculumConfig(),
    )

    pool = PrefixReplayPool(PrefixReplayConfig(ratio=0.5), seed=0)
    source = TrainSource([env], prefix_replay=pool)

    # Step 0: draw 2 fresh groups; one emits a fork point with mixed rewards.
    req0 = source.next_task(step=0)
    assert req0.fork_point is None

    fp = ForkPoint(
        messages=[{"role": "user", "content": "Are you sure?"}],
        snapshot={"id": "snap-step0"},
        restore_path="/tmp/snap-step0.restore",
        tag="end_of_rollout",
    )
    group0 = [
        _make_episode("test_env", req0.group_id, 1.0, [fp], ep_id="e1"),
        _make_episode("test_env", req0.group_id, 0.0, [], ep_id="e2"),
    ]
    source.on_result(group0)
    source.close_groups([req0.group_id])

    # Step transition 0 -> 1: ratio=0.5, num_groups=2 -> K=1 forked group queued.
    cleanup0 = pool.advance_step(step=1, num_groups=2)
    assert cleanup0 == []

    # Step 1: first draw is the forked group; second draw backfills a fresh task.
    fork_req = source.next_task(step=1)
    assert fork_req.fork_point is not None
    assert fork_req.fork_point["restore_path"] == "/tmp/snap-step0.restore"
    assert fork_req.task.key == req0.task.key

    fresh_req = source.next_task(step=1)
    assert fresh_req.fork_point is None

    # Closing the forked group queues its checkpoint into pool.drain_cleanup().
    source.close_groups([fork_req.group_id])
    released = pool.drain_cleanup()
    assert len(released) == 1
    assert released[0].snapshots == [{"id": "snap-step0"}]
    assert released[0].restore_paths == ["/tmp/snap-step0.restore"]

    # Metrics report prefix_replay/* keys.
    m = source.metrics()
    assert m["prefix_replay/candidates"] == 1.0
    assert m["prefix_replay/selected"] == 1.0
    # Dispatched count is snapshotted at the end of the step when advance_step runs.
    pool.advance_step(step=2, num_groups=2)
    assert source.metrics()["prefix_replay/dispatched"] == 1.0


def test_forked_groups_do_not_contaminate_difficulty_pool_sampler():
    tasks = [_make_task(f"k{i}") for i in range(4)]
    env = MagicMock()
    env.name = "test_env"
    env.tasks = tasks
    env.num_tasks = len(tasks)
    env.config = SimpleNamespace(
        ratio=1.0,
        group_size=2,
        curriculum=CurriculumConfig(sampler=DifficultyPoolSamplerConfig()),
    )

    pool = PrefixReplayPool(PrefixReplayConfig(ratio=0.5), seed=0)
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
    pool.advance_step(step=1, num_groups=2)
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


def test_pool_protects_shared_resources_and_cleans_distinct_ones():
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
    cleanup = pool.advance_step(step=1, num_groups=1)
    assert len(cleanup) == 1
    # Distinct unselected snapshot "s_old" IS cleaned up; shared restore_path is protected while live.
    assert cleanup[0].snapshots == [{"id": "s_old"}]
    assert cleanup[0].restore_paths == []

    picked = pool.pop_next()
    assert picked is not None
    pool.mark_dispatched("g-fork", picked)
    # Advancing step 2 reports the 1 dispatched fork from step 1.
    pool.advance_step(step=2, num_groups=1)
    assert pool.metrics()["prefix_replay/dispatched"] == 1.0

    # Once the forked group finishes, the shared restore_path and picked snapshot are finally released.
    pool.release_groups(["g-fork"])
    final_cleanup = pool.drain_cleanup()
    assert len(final_cleanup) == 1
    assert final_cleanup[0].snapshots == [{"id": "s_new"}]
    assert final_cleanup[0].restore_paths == ["/tmp/shared.restore"]


def test_adopted_resumed_groups_respect_fork_depth_and_stage_or_cleanup():
    tasks = [_make_task(f"k{i}") for i in range(4)]
    env = MagicMock()
    env.name = "test_env"
    env.tasks = tasks
    env.num_tasks = len(tasks)
    env.config = SimpleNamespace(
        ratio=1.0,
        group_size=2,
        curriculum=CurriculumConfig(sampler=DifficultyPoolSamplerConfig()),
    )

    pool = PrefixReplayPool(PrefixReplayConfig(ratio=0.5), seed=0)
    source = TrainSource([env], prefix_replay=pool)
    sampler = source.curricula["test_env"].sampler
    sampler.task_rewards["k0"] = 0.25

    # Simulate rollout-checkpoint resume: open_groups adopted without _group_meta.
    source.adopt_open_groups({"g-resumed-fork": ("test_env", "k0", 2), "g-resumed-fresh": ("test_env", "k1", 2)}, [])

    # 1. Adopted forked group finishes with reward 1.0 -> must NOT overwrite k0's sampler reward,
    #    and must queue its emitted snapshot for cleanup.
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

    cleanup = pool.advance_step(step=1, num_groups=2)
    assert len(cleanup) == 1
    assert cleanup[0].snapshots == [{"id": "s-resumed-fork"}]
    picked = pool.pop_next()
    assert picked is not None
    assert picked.task.key == "k1"
    assert picked.fork_point.snapshot == {"id": "s-resumed-fresh"}


def test_fork_point_acknowledgement_scope():
    from prime_rl.env.fork import acknowledge_fork_point, fork_point_scope, is_fork_point_acknowledged

    assert not is_fork_point_acknowledged()
    fp = ForkPoint(messages=[{"role": "user", "content": "hi"}], prefix_nodes=1)
    with fork_point_scope(fp):
        assert not is_fork_point_acknowledged()
        acknowledge_fork_point()
        assert is_fork_point_acknowledged()
    # Scope exit resets the flag.
    assert not is_fork_point_acknowledged()


@pytest.mark.asyncio
async def test_worker_requires_fork_acknowledgement_without_restore_path():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig

    from prime_rl.env.fork import FORK_APPLIED_KEY, acknowledge_fork_point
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
        worker.env = SimpleNamespace(
            slots=lambda task: (dummy_slot,),
            run_slot=_run_slot,
        )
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
async def test_cleanup_prefix_replay_confines_restore_paths_and_updates_ledger(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from prime_rl.orchestrator.ckpt import SnapshotLedger
    from prime_rl.orchestrator.orchestrator import Orchestrator
    from prime_rl.orchestrator.prefix_replay import CleanupItem

    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    inside = out_dir / "ep.restore"
    inside.write_text("ok")

    outside = tmp_path / "outside.restore"
    outside.write_text("do-not-delete")

    escape_link = out_dir / "escape.restore"
    escape_link.symlink_to(outside)

    ledger = SnapshotLedger(tmp_path / "ckpt" / "snapshots.json")
    ledger.orphan([{"id": "s-ok"}, {"id": "s-fail"}])

    env_mock = SimpleNamespace(discard=AsyncMock(return_value=["s-ok"]))
    orch = Orchestrator.__new__(Orchestrator)
    orch.config = SimpleNamespace(output_dir=out_dir)
    orch.ckpt_manager = SimpleNamespace(snapshots=ledger)
    orch.train_envs = SimpleNamespace(get=lambda name: env_mock)

    await orch.cleanup_prefix_replay(
        [
            CleanupItem(
                env_name="test_env",
                snapshots=[{"id": "s-ok"}, {"id": "s-fail"}],
                restore_paths=[str(inside), str(outside), str(escape_link)],
            )
        ]
    )

    assert not inside.exists()
    assert outside.exists()
    assert escape_link.exists()
    # s-ok removed from ledger.orphans; s-fail retained for next sweep.
    assert [s["id"] for s in ledger.orphans] == ["s-fail"]


@pytest.mark.asyncio
async def test_snapshot_ledger_protects_live_prefix_replay_snapshots_and_sweeps_after_crash(tmp_path):
    from prime_rl.orchestrator.ckpt import SnapshotLedger

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    ledger = SnapshotLedger(ckpt_dir / "snapshots.json")

    pool = PrefixReplayPool(
        PrefixReplayConfig(ratio=0.5),
        seed=0,
        on_snapshots_seen=ledger.orphan,
    )
    fp_live = ForkPoint(snapshot={"id": "s-live"})
    fp_discarded = ForkPoint(snapshot={"id": "s-discarded"})

    # Mixed group -> staged; all-1 group -> immediately queued for cleanup.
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

    # Advance step snapshots the emitted count metric.
    pool.advance_step(step=1, num_groups=2)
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
async def test_fork_point_acknowledgement_propagates_from_child_tasks_and_threads():
    import asyncio

    from prime_rl.env.fork import acknowledge_fork_point, fork_point_scope, is_fork_point_acknowledged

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
async def test_snapshot_ledger_sweep_preserves_concurrent_orphan_and_mark_deleted(tmp_path):
    from prime_rl.orchestrator.ckpt import SnapshotLedger

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    ledger = SnapshotLedger(ckpt_dir / "snapshots.json")
    ledger.orphan([{"id": "s-held"}, {"id": "s-sweep-ok"}, {"id": "s-marked-during-await"}])

    async def _discard(snaps: list[dict]) -> list[str]:
        # Simulate concurrent mutations while discard() is awaiting:
        # 1. A new prefix-replay snapshot is orphaned.
        ledger.orphan([{"id": "s-new-during-await"}])
        # 2. cleanup_prefix_replay deletes s-marked-during-await and calls mark_deleted().
        ledger.mark_deleted({"s-marked-during-await"})
        # discard() only reports s-sweep-ok as deleted (e.g. s-marked-during-await was already gone).
        return ["s-sweep-ok"]

    n = await ledger.sweep(ckpt_dir, _discard, held_ids={"s-held"})
    assert n == 1
    assert {s["id"] for s in ledger.orphans} == {"s-held", "s-new-during-await"}
    # Persisted on disk as well.
    reloaded = SnapshotLedger(ckpt_dir / "snapshots.json")
    assert {s["id"] for s in reloaded.orphans} == {"s-held", "s-new-during-await"}
