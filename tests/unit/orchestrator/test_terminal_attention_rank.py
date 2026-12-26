from __future__ import annotations

import pytest
import verifiers.v1 as vf
from verifiers.v1.trace import AgentInfo, TraceTask
from verifiers.v1.task import TaskData

from prime_rl.env.heads import EpisodeHead, TaskHead, TraceHead, trace_head
from prime_rl.orchestrator.algo.base import has_uniform_reward
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm, _rank_terminal_group


def _head(cost: int, *, solved: bool = True, budget: int = 50) -> TraceHead:
    return TraceHead(
        id=str(cost), task=TaskHead(type="KVTask", hash="same-task"),
        reward=float(solved), rewards={"v9": vf.Reward(score=float(solved), weight=1.0)},
        info={"v9_limit": budget},
        metrics={"v9_correct": int(solved), "v9_budget": budget, "v9_peak": 20, "v9_attention": cost},
        stop_condition="agent_completed", ok=True, has_sampled_tokens=True, num_turns=1,
    )


def test_terminal_rank_preserves_exact_pairwise_math_and_unpaid_zero():
    pytest.importorskip("verifiers.v1.kv.rank")
    traces = [_head(100), _head(200), _head(300, solved=False)]
    _rank_terminal_group(traces)
    assert [trace.reward for trace in traces] == [1.25, 1.0, 0.0]
    assert [trace.metrics["rank_bonus"] for trace in traces] == [0.25, 0.0, 0.0]
    assert [trace.rewards["v9"].value for trace in traces] == [1.25, 1.0, 0.0]


@pytest.mark.parametrize("field,value", [("is_format_violation", True), ("is_timeout", True)])
def test_terminal_rank_rejects_unclean_paid_heads(field, value):
    pytest.importorskip("verifiers.v1.kv.rank")
    traces = [_head(100), _head(200)]
    setattr(traces[0], field, value)
    with pytest.raises(ValueError, match="unclean paid"):
        _rank_terminal_group(traces)
    assert [trace.reward for trace in traces] == [1.0, 1.0]


def test_terminal_rank_rejects_mixed_budget_and_missing_attention():
    pytest.importorskip("verifiers.v1.kv.rank")
    with pytest.raises(ValueError, match="mixed task or budget"):
        _rank_terminal_group([_head(100), _head(200, budget=60)])
    traces = [_head(100), _head(200)]
    traces[0].metrics["v9_attention"] = None
    with pytest.raises(ValueError, match="missing cost"):
        _rank_terminal_group(traces)


def test_ordinary_grpo_group_is_not_terminal_ranked():
    trace = TraceHead(id="ordinary", task=TaskHead(type="ordinary"), reward=0.5)
    _rank_terminal_group([trace])
    assert trace.reward == 0.5
    assert not trace.metrics


@pytest.mark.asyncio
async def test_prepare_group_ranks_before_uniform_reward_admission():
    pytest.importorskip("verifiers.v1.kv.rank")
    traces = [_head(100), _head(200)]
    assert has_uniform_reward(traces)
    episode = EpisodeHead(id="episode", task=traces[0].task, ok=True, traces=traces)
    algorithm = object.__new__(GRPOAlgorithm)
    await algorithm.prepare_group([episode])
    assert not has_uniform_reward(traces)


def test_trace_head_projects_terminal_validation_metadata():
    trace = vf.Trace(
        id="trace", task=TraceTask(type="KVTask", data=TaskData()), agent=AgentInfo(config=vf.AgentConfig()),
        info={"v9_limit": 50, "private_graph_info": "not copied"},
    )
    trace.stop_condition = "format_violation"
    head = trace_head(trace, training=False)
    assert head.info == {"v9_limit": 50}
    assert head.is_format_violation is True
