"""Tests for unified linear cost and critical-path time length penalty."""

from __future__ import annotations

import asyncio

import pytest
import verifiers.v1 as vf
from verifiers.v1.trace import Checkpoint, TimeSpan
from verifiers.v1.types import AssistantMessage, ToolCall, ToolMessage, UserMessage

from prime_rl.configs.blocks.algorithm import GRPOAlgoConfig
from prime_rl.configs.blocks.length_penalty import (
    LengthPenaltyConfig,
    ModelPricingConfig,
    ToolPricingConfig,
)
from prime_rl.env.heads import episode_head
from prime_rl.orchestrator.algo.budget import (
    TOOL_EVENTS_INFO_KEY,
    evaluate_budget,
    extract_execution_graph,
)
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.credit import trace_budget_cost, trace_budget_time, trace_shaped_reward


class _TraceBuilder:
    """Helper for assembling realistic multi-turn / multi-agent ``vf.Trace`` graphs."""

    def __init__(self, *, agent_start: float = 0.0, agent_end: float = 0.0) -> None:
        self.nodes: list[vf.MessageNode] = []
        self.calls: list[vf.ModelCall] = []
        self.checkpoints: list[Checkpoint] = []
        self.info: dict = {}
        self.agent_start = agent_start
        self.agent_end = agent_end

    def add_user(self, parent: int | None, content: str = "q") -> int:
        self.nodes.append(vf.MessageNode(parent=parent, message=UserMessage(content=content)))
        return len(self.nodes) - 1

    def add_tool_result(self, parent: int, tool_call_id: str, name: str = "tool", content: str = "ok") -> int:
        self.nodes.append(
            vf.MessageNode(
                parent=parent,
                message=ToolMessage(tool_call_id=tool_call_id, name=name, content=content),
            )
        )
        return len(self.nodes) - 1

    def add_turn(
        self,
        parent: int | None,
        *,
        input_tokens: int,
        output_tokens: int,
        start: float,
        end: float,
        model: str = "policy",
        tool_calls: list[ToolCall] | None = None,
        links: list[tuple[int, str]] = (),
        cached_reported: int | None = None,
    ) -> int:
        node_id = len(self.nodes)
        self.nodes.append(
            vf.MessageNode(
                parent=parent,
                message=AssistantMessage(content="a", tool_calls=tool_calls),
                sampled=True,
                token_ids=[1] * max(output_tokens, 1),
                mask=[True] * max(output_tokens, 1),
                semantic_parents=[vf.ParentLink(node=src, type=kind) for src, kind in links],
            )
        )
        prompt = input_tokens - (cached_reported or 0)
        self.calls.append(
            vf.ModelCall(
                node=node_id,
                model=model,
                usage=vf.Usage(
                    prompt_tokens=prompt,
                    cached_input_tokens=cached_reported,
                    completion_tokens=output_tokens,
                ),
                time=TimeSpan(start=start, end=end),
            )
        )
        return node_id

    def build(self, reward: float = 1.0) -> vf.Trace:
        trace = vf.Trace[vf.TaskData](
            task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
            agent=vf.AgentInfo(config=vf.AgentConfig()),
            nodes=self.nodes,
            calls=self.calls,
            checkpoints=self.checkpoints,
            info=self.info,
            rewards={"reward": vf.Reward(score=reward)},
            ok=True,
        )
        trace.timing.agent.start = self.agent_start
        trace.timing.agent.end = self.agent_end
        return trace


def test_deterministic_prefix_cache_split_and_model_overrides():
    """Uncached vs cached input tokens follow the physical prefix tree (immune to noisy engine
    cache reporting), and model_overrides price heterogeneous subagent models independently."""
    b = _TraceBuilder()
    u0 = b.add_user(None)
    # Turn 1: 1000 input (all uncached), 100 output -> prev_total = 1100
    c0 = b.add_turn(u0, input_tokens=1000, output_tokens=100, start=10.0, end=12.0, model="main", cached_reported=0)
    t0 = b.add_tool_result(c0, "tc1", "search")
    # Turn 2: 1400 input -> 300 uncached + 1100 cached (even though engine reported cached=0!), 200 output
    b.add_turn(t0, input_tokens=1400, output_tokens=200, start=15.0, end=17.0, model="main", cached_reported=0)
    # Subagent root (fresh context, separate model): 500 uncached, 0 cached, 50 output
    su0 = b.add_user(None)
    b.add_turn(
        su0,
        input_tokens=500,
        output_tokens=50,
        start=12.5,
        end=14.0,
        model="fast-sub",
        links=[(c0, "subagent_call")],
    )

    graph = extract_execution_graph(b.build())
    cfg = LengthPenaltyConfig(
        lambda_cost=1.0,
        lambda_time=1.0,
        model=ModelPricingConfig(
            input_cost_per_million=2.0,
            cached_input_cost_per_million=0.2,
            output_cost_per_million=10.0,
            overhead_seconds=0.5,
            input_tokens_per_second=1000.0,
            cached_input_tokens_per_second=10000.0,
            output_tokens_per_second=100.0,
        ),
        model_overrides={
            "fast-sub": ModelPricingConfig(
                input_cost_per_million=0.5,
                output_cost_per_million=2.0,
                overhead_seconds=0.2,
                input_tokens_per_second=2000.0,
                output_tokens_per_second=200.0,
            )
        },
    )
    budget = evaluate_budget(graph, cfg)

    expected_main_cost = (1300 * 2.0 + 1100 * 0.2 + 300 * 10.0) / 1e6
    expected_sub_cost = (500 * 0.5 + 50 * 2.0) / 1e6
    assert budget.model_cost == pytest.approx(expected_main_cost + expected_sub_cost)
    assert budget.tool_cost == pytest.approx(0.0)
    assert budget.cost == pytest.approx(expected_main_cost + expected_sub_cost)


def test_overhead_seconds_penalizes_more_sequential_turns():
    """overhead_seconds is per model call on the critical path, so 3 turns pay 3x overhead vs 1 turn."""
    b1 = _TraceBuilder()
    u = b1.add_user(None)
    b1.add_turn(u, input_tokens=100, output_tokens=300, start=1.0, end=2.0)

    b3 = _TraceBuilder()
    u = b3.add_user(None)
    n = b3.add_turn(u, input_tokens=100, output_tokens=100, start=1.0, end=2.0)
    n = b3.add_turn(n, input_tokens=200, output_tokens=100, start=2.0, end=3.0)
    b3.add_turn(n, input_tokens=300, output_tokens=100, start=3.0, end=4.0)

    cfg = LengthPenaltyConfig(
        lambda_time=1.0,
        model=ModelPricingConfig(overhead_seconds=1.5, output_tokens_per_second=100.0),
    )
    t1 = evaluate_budget(extract_execution_graph(b1.build()), cfg).time
    t3 = evaluate_budget(extract_execution_graph(b3.build()), cfg).time
    # Both generate 300 output tokens (3.0s decode) and 0s tool gap; difference is exactly 2 * 1.5s overhead.
    assert t1 == pytest.approx(1.5 + 3.0)
    assert t3 == pytest.approx(4.5 + 3.0)


def test_hybrid_tool_latency_actual_override_and_modeled():
    """Hybrid tool timing uses actual wall-clock gaps by default, switches to modeled latency
    (max across parallel tool calls in a turn) when all tools in a turn have overrides or
    default_latency_seconds is set, and respects max_actual_gap_seconds."""
    b = _TraceBuilder()
    u = b.add_user(None)
    c0 = b.add_turn(
        u,
        input_tokens=100,
        output_tokens=100,
        start=10.0,
        end=11.0,
        tool_calls=[
            ToolCall(id="tc1", name="web_search", arguments='{"q":"a"}'),
            ToolCall(id="tc2", name="fetch", arguments='{"u":"b"}'),
        ],
    )
    t1 = b.add_tool_result(c0, "tc1", "web_search")
    t2 = b.add_tool_result(t1, "tc2", "fetch")
    # Real wall-clock gap between c0.end (11.0) and c1.start (21.0) is 10.0s.
    b.add_turn(t2, input_tokens=200, output_tokens=100, start=21.0, end=22.0)

    graph = extract_execution_graph(b.build())
    base_model = ModelPricingConfig(output_tokens_per_second=100.0)  # 1s + 1s = 2s model time

    # 1. Pure actual (no overrides): 2s model + 10s actual gap = 12s
    cfg_actual = LengthPenaltyConfig(model=base_model, tools=ToolPricingConfig(costs={"web_search": 0.005}))
    b_actual = evaluate_budget(graph, cfg_actual)
    assert b_actual.time == pytest.approx(12.0)
    assert b_actual.tool_cost == pytest.approx(0.005)

    # 2. Capped actual gap: 2s model + 4s cap = 6s
    cfg_cap = LengthPenaltyConfig(model=base_model, tools=ToolPricingConfig(max_actual_gap_seconds=4.0))
    assert evaluate_budget(graph, cfg_cap).time == pytest.approx(6.0)

    # 3. Partial override (only web_search has latency, fetch does not): falls back to actual gap (10s)
    cfg_partial = LengthPenaltyConfig(model=base_model, tools=ToolPricingConfig(latencies={"web_search": 1.5}))
    assert evaluate_budget(graph, cfg_partial).time == pytest.approx(12.0)

    # 4. Both tools have modeled latencies -> max(1.5, 2.5) = 2.5s
    cfg_par = LengthPenaltyConfig(
        model=base_model,
        tools=ToolPricingConfig(latencies={"web_search": 1.5, "fetch": 2.5}),
    )
    assert evaluate_budget(graph, cfg_par).time == pytest.approx(2.0 + 2.5)

    # 5. Pure modeled via default_latency_seconds=0.5 (replaces unoverridden fetch with 0.5s) -> max(1.5, 0.5) = 1.5s
    cfg_default_lat = LengthPenaltyConfig(
        model=base_model,
        tools=ToolPricingConfig(default_latency_seconds=0.5, latencies={"web_search": 1.5}),
    )
    assert evaluate_budget(graph, cfg_default_lat).time == pytest.approx(2.0 + 1.5)


def test_harness_tool_events_override_and_toml_precedence():
    """Harnesses can publish structured tool_events on trace.info (e.g. decomposing an ipython
    call into multiple sub-tool charges with per-call costs/latencies), and TOML rate-card
    entries override harness values live."""
    b = _TraceBuilder()
    u = b.add_user(None)
    c0 = b.add_turn(
        u,
        input_tokens=100,
        output_tokens=100,
        start=10.0,
        end=11.0,
        tool_calls=[ToolCall(id="ipy_1", name="ipython", arguments='search("x"); search("y"); fetch("z")')],
    )
    t0 = b.add_tool_result(c0, "ipy_1", "ipython")
    b.add_turn(t0, input_tokens=200, output_tokens=100, start=21.0, end=22.0)
    b.info[TOOL_EVENTS_INFO_KEY] = [
        {"tool_call_id": "ipy_1", "kind": "web_search", "count": 2, "cost": 0.01, "latency_s": 1.2},
        {"tool_call_id": "ipy_1", "kind": "fetch", "count": 1, "cost": 0.003, "latency_s": 2.0},
    ]

    graph = extract_execution_graph(b.build())
    base_model = ModelPricingConfig(output_tokens_per_second=100.0)  # 2s total model time

    # Uses harness-provided costs and latencies directly when TOML doesn't override them.
    b_harness = evaluate_budget(graph, LengthPenaltyConfig(model=base_model))
    assert b_harness.tool_cost == pytest.approx(0.013)
    assert b_harness.time == pytest.approx(2.0 + 2.0)  # max(1.2, 2.0)

    # Explicit TOML overrides take precedence live (count=2 * 0.02 = 0.04, latency=3.5s).
    b_toml = evaluate_budget(
        graph,
        LengthPenaltyConfig(
            model=base_model,
            tools=ToolPricingConfig(costs={"web_search": 0.02}, latencies={"web_search": 3.5}),
        ),
    )
    assert b_toml.tool_cost == pytest.approx(0.04 + 0.003)
    assert b_toml.time == pytest.approx(2.0 + 3.5)


def test_sync_parallel_subagents_critical_path_no_sibling_pollution():
    """Two parallel subagents pay additive total cost, while critical-path time takes the max
    modeled branch without polluting an earlier-finishing sibling with the slower sibling's real
    wall-clock wait."""
    b = _TraceBuilder()
    u = b.add_user(None)
    # Parent turn 0: modeled 1.0s
    p0 = b.add_turn(u, input_tokens=100, output_tokens=100, start=0.0, end=1.0)
    # Subagent A: finished FAST in real wall-clock (1.1 -> 5.0), SLOW in modeled time (800 out -> 8.0s)
    sa = b.add_user(None)
    a0 = b.add_turn(sa, input_tokens=100, output_tokens=800, start=1.1, end=5.0, links=[(p0, "subagent_call")])
    # Subagent B: finished SLOW in real wall-clock (1.1 -> 20.0), FAST in modeled time (200 out -> 2.0s)
    sb = b.add_user(None)
    b0 = b.add_turn(sb, input_tokens=100, output_tokens=200, start=1.1, end=20.0, links=[(p0, "subagent_call")])
    # Parent turn 1 resumes at 20.1 (0.1s post-join tail), modeled 1.0s
    p1 = b.add_turn(
        p0,
        input_tokens=300,
        output_tokens=100,
        start=20.1,
        end=21.1,
        links=[(p0, "continuation"), (a0, "subagent_return"), (b0, "subagent_return")],
    )
    # Add a cancel back-edge cycle to verify cycle safety!
    b.nodes[a0].semantic_parents.append(vf.ParentLink(node=p1, type="subagent_cancel"))

    graph = extract_execution_graph(b.build())
    cfg = LengthPenaltyConfig(
        model=ModelPricingConfig(
            input_cost_per_million=0.0, output_cost_per_million=1000.0, output_tokens_per_second=100.0
        ),
    )
    budget = evaluate_budget(graph, cfg)

    # Cost is additive over all 4 calls: (100 + 800 + 200 + 100) = 1200 output tokens
    assert budget.cost == pytest.approx(1200 * 1000.0 / 1e6)
    # Critical path: p0 (1.0) + pre-spawn (0.1) + max(A=8.0, B=2.0) + post-join tail (0.1) + p1 (1.0) = 10.2s!
    # Crucially NOT polluted by (20.1 - 5.0 = 15.1s) waiting on sibling B!
    assert budget.time == pytest.approx(10.2)


def test_ipython_pre_spawn_work_and_sequential_and_staged_subagent_waves():
    """Inside a single ipython turn:
    - Local Python work before subagent_call (pre-spawn gap) and after subagent_return (post-join gap) is preserved.
    - Sequential subagents called one after another inside one ipython turn chain sequentially with inter-wave work.
    - Parallel wave [S1, S2] followed by S3 takes max(S1, S2) + merge_gap + S3 without sibling pollution."""
    cfg = LengthPenaltyConfig(model=ModelPricingConfig(output_tokens_per_second=100.0))

    # 1. Pre-spawn (8s) + S1 (modeled 3s) + post-return (4s) inside one ipython call
    b1 = _TraceBuilder()
    u = b1.add_user(None)
    p0 = b1.add_turn(
        u,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="ipy1", name="ipython", arguments="df=load(); r=subagent(); plot(r)")],
    )
    s1u = b1.add_user(None)
    s1 = b1.add_turn(s1u, input_tokens=100, output_tokens=300, start=9.0, end=15.0, links=[(p0, "subagent_call")])
    b1.add_turn(
        p0,
        input_tokens=200,
        output_tokens=100,
        start=19.0,
        end=20.0,
        links=[(p0, "continuation"), (s1, "subagent_return")],
    )
    # p0(1) + pre-spawn(8) + s1(3) + post-return(4) + p1(1) = 17.0s
    assert evaluate_budget(extract_execution_graph(b1.build()), cfg).time == pytest.approx(17.0)

    # 2. Fork-join-then-fork in ONE ipython turn:
    #    [S1, S2] run in parallel (S1 real 1.1->5.0 modeled 6s; S2 real 1.1->10.0 modeled 2s),
    #    then 3s local merge (10.0->13.0), then S3 (real 13.0->18.0 modeled 4s), then 0.5s return (18.5).
    b2 = _TraceBuilder()
    u = b2.add_user(None)
    p0 = b2.add_turn(u, input_tokens=100, output_tokens=100, start=0.0, end=1.0)
    su1 = b2.add_user(None)
    s1 = b2.add_turn(su1, input_tokens=100, output_tokens=600, start=1.1, end=5.0, links=[(p0, "subagent_call")])
    su2 = b2.add_user(None)
    s2 = b2.add_turn(su2, input_tokens=100, output_tokens=200, start=1.1, end=10.0, links=[(p0, "subagent_call")])
    su3 = b2.add_user(None)
    s3 = b2.add_turn(su3, input_tokens=100, output_tokens=400, start=13.0, end=18.0, links=[(p0, "subagent_call")])
    b2.add_turn(
        p0,
        input_tokens=200,
        output_tokens=100,
        start=18.5,
        end=19.5,
        links=[(p0, "continuation"), (s1, "subagent_return"), (s2, "subagent_return"), (s3, "subagent_return")],
    )
    # p0(1) + pre(0.1) + max(S1=6, S2=2) + merge(3.0) + S3(4.0) + tail(0.5) + p1(1) = 15.6s!
    assert evaluate_budget(extract_execution_graph(b2.build()), cfg).time == pytest.approx(15.6)


def test_async_subagent_both_waiting_and_early_finish_cases():
    """Async subagent running concurrently with parent work:
    - Case 1 (parent blocks awaiting slow async child): critical path goes through child.
    - Case 2 (child finishes early while parent keeps working): child drops off critical path."""
    cfg = LengthPenaltyConfig(model=ModelPricingConfig(output_tokens_per_second=100.0))

    # Case 1: Parent spawns child at p0 (1s), does quick p1 (1s, 0.5s gap), waits for child before p2 (1s).
    # Child takes 10s modeled (1000 out) and real wall-clock 1.1 -> 15.0 (p2 starts at 15.0).
    b1 = _TraceBuilder()
    u = b1.add_user(None)
    p0 = b1.add_turn(u, input_tokens=100, output_tokens=100, start=0.0, end=1.0)
    sc = b1.add_user(None)
    c0 = b1.add_turn(sc, input_tokens=100, output_tokens=1000, start=1.1, end=15.0, links=[(p0, "subagent_call")])
    p1 = b1.add_turn(p0, input_tokens=150, output_tokens=100, start=1.5, end=2.5, links=[(p0, "continuation")])
    b1.add_turn(
        p1,
        input_tokens=200,
        output_tokens=100,
        start=15.0,
        end=16.0,
        links=[(p1, "continuation"), (c0, "subagent_return")],
    )
    # Parent path p0(1) + 0.5 + p1(1) + 0 + p2(1) = 3.5s; Child path p0(1) + spawn(0.1) + c0(10) + 0 + p2(1) = 12.1s.
    assert evaluate_budget(extract_execution_graph(b1.build()), cfg).time == pytest.approx(12.1)

    # Case 2: Child finishes early (real 1.1 -> 2.0, modeled 2s) while parent does heavy p1 (5s modeled, real 1.5 -> 6.5)
    # and a 4s tool before p2 (real 10.5 -> 11.5, modeled 1s).
    b2 = _TraceBuilder()
    u = b2.add_user(None)
    p0 = b2.add_turn(u, input_tokens=100, output_tokens=100, start=0.0, end=1.0)
    sc = b2.add_user(None)
    c0 = b2.add_turn(sc, input_tokens=100, output_tokens=200, start=1.1, end=2.0, links=[(p0, "subagent_call")])
    p1 = b2.add_turn(p0, input_tokens=150, output_tokens=500, start=1.5, end=6.5, links=[(p0, "continuation")])
    b2.add_turn(
        p1,
        input_tokens=200,
        output_tokens=100,
        start=10.5,
        end=11.5,
        links=[(p1, "continuation"), (c0, "subagent_return")],
    )
    # Parent path: p0(1) + 0.5 + p1(5) + 4.0 + p2(1) = 11.5s; Child path: p0(1) + c0(2) + p2(1) = 4.0s -> 11.5s!
    assert evaluate_budget(extract_execution_graph(b2.build()), cfg).time == pytest.approx(11.5)


def test_unlinked_subagents_and_bash_compaction_without_semantic_parents():
    """Harnesses without semantic_parents (Claude Code, Codex multi-agent, bash compaction)
    recover fork-join subagents and sequential compaction from wall-clock containment."""
    cfg = LengthPenaltyConfig(model=ModelPricingConfig(output_tokens_per_second=100.0))

    # Two parallel unlinked subagent branches inside parent gap [1.0, 20.0].
    b = _TraceBuilder()
    u = b.add_user(None)
    p0 = b.add_turn(u, input_tokens=100, output_tokens=100, start=0.0, end=1.0)
    s1 = b.add_user(None)
    b.add_turn(s1, input_tokens=100, output_tokens=600, start=1.2, end=8.0)  # modeled 6s
    s2 = b.add_user(None)
    b.add_turn(s2, input_tokens=100, output_tokens=300, start=1.3, end=19.8)  # modeled 3s
    b.add_turn(p0, input_tokens=200, output_tokens=100, start=20.0, end=21.0)  # 0.2s post-join tail
    # p0(1) + pre-spawn(0.2) + max(6, 3) + 0.2 + p1(1) = 8.4s
    assert evaluate_budget(extract_execution_graph(b.build()), cfg).time == pytest.approx(8.4)

    # Bash compaction: new root branch starting strictly after previous branch ended.
    bc = _TraceBuilder()
    u1 = bc.add_user(None)
    bc.add_turn(u1, input_tokens=100, output_tokens=200, start=0.0, end=2.0)  # 2s
    u2 = bc.add_user(None)
    bc.add_turn(u2, input_tokens=50, output_tokens=300, start=3.0, end=6.0)  # 1s gap + 3s
    assert evaluate_budget(extract_execution_graph(bc.build()), cfg).time == pytest.approx(6.0)


def test_compaction_attempt_retries_chain_sequentially():
    """Multiple compaction_attempt calls sharing the same parent execute sequentially, not in parallel."""
    b = _TraceBuilder()
    u = b.add_user(None)
    p0 = b.add_turn(u, input_tokens=100, output_tokens=100, start=0.0, end=1.0)  # 1s
    s1 = b.add_user(p0)
    b.add_turn(s1, input_tokens=100, output_tokens=200, start=1.0, end=3.0, links=[(p0, "compaction_attempt")])  # 2s
    s2 = b.add_user(p0)
    a2 = b.add_turn(
        s2, input_tokens=100, output_tokens=300, start=3.0, end=6.0, links=[(p0, "compaction_attempt")]
    )  # 3s
    r0 = b.add_user(None)
    b.add_turn(r0, input_tokens=50, output_tokens=100, start=6.0, end=7.0, links=[(a2, "compaction")])  # 1s

    cfg = LengthPenaltyConfig(model=ModelPricingConfig(output_tokens_per_second=100.0))
    # Sequential chain: 1 + 2 + 3 + 1 = 7.0s (NOT max(2, 3)!)
    assert evaluate_budget(extract_execution_graph(b.build()), cfg).time == pytest.approx(7.0)


def test_background_tool_job_edges_exact_under_fast_slow_and_long_parallel_work():
    """A background tool that takes t_fg=5s foreground + 25s background (D_bg=30s total) gives
    exact critical-path time regardless of training GPU vs modeled GPU speed."""
    b = _TraceBuilder()
    u = b.add_user(None)
    # Turn 0: launches bg1 (modeled 1s, real 0 -> 1s)
    c0 = b.add_turn(
        u,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="launch_1", name="bash", arguments='{"cmd":"make &"}')],
    )
    t0 = b.add_tool_result(c0, "launch_1", "bash")
    # Turn 1: runs after 5s foreground wait (real 6 -> 31s on loaded GPU), calls await(bg1)
    c1 = b.add_turn(
        t0,
        input_tokens=150,
        output_tokens=200,
        start=6.0,
        end=31.0,
        tool_calls=[ToolCall(id="wait_1", name="await_shell", arguments='{"id":"bg1"}')],
    )
    t1 = b.add_tool_result(c1, "wait_1", "await_shell")
    # Turn 2: real wait was 0s because loaded GPU took 25s during turn 1 (31 -> 32s)
    b.add_turn(t1, input_tokens=200, output_tokens=100, start=31.0, end=32.0)

    b.info[TOOL_EVENTS_INFO_KEY] = [
        {"tool_call_id": "launch_1", "kind": "bash", "job_id": "bg1", "latency_s": 5.0},
        {"tool_call_id": "wait_1", "kind": "await_shell", "awaits_job_id": "bg1", "job_duration_s": 30.0},
    ]
    graph = extract_execution_graph(b.build())

    # Fast modeled GPU: c0(1s) + c1(2s) + c2(1s). Parent path = 1+5+2+0+1 = 9s; bg1 path = 1+30+1 = 32s!
    cfg_fast = LengthPenaltyConfig(model=ModelPricingConfig(output_tokens_per_second=100.0))
    assert evaluate_budget(graph, cfg_fast).time == pytest.approx(32.0)

    # Very slow modeled GPU where c1 alone takes 40s (output_tokens_per_second=5):
    # c0(20s) + 5 + c1(40s) + c2(20s) = 85s > bg1 path (20+30+20 = 70s) -> bg1 drops off critical path!
    cfg_slow = LengthPenaltyConfig(model=ModelPricingConfig(output_tokens_per_second=5.0))
    assert evaluate_budget(graph, cfg_slow).time == pytest.approx(85.0)


def test_native_async_tool_call_id_edge():
    """A native tool_call_id emitted on turn 0 whose ToolMessage arrives before turn 2 creates
    an async causal edge from turn 0 to turn 2."""
    b = _TraceBuilder()
    u = b.add_user(None)
    c0 = b.add_turn(
        u,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="async_1", name="deep_search", arguments="{}")],
    )
    # Turn 1 runs immediately without waiting for async_1 (0.2s gap)
    c1 = b.add_turn(c0, input_tokens=150, output_tokens=100, start=1.2, end=2.2)
    # ToolMessage for async_1 arrives before turn 2
    t_async = b.add_tool_result(c1, "async_1", "deep_search")
    b.add_turn(t_async, input_tokens=200, output_tokens=100, start=10.0, end=11.0)

    graph = extract_execution_graph(b.build())
    assert any(e.src == 0 and e.dst == 2 and e.tool_refs == [(0, 0)] for e in graph.edges)

    # Modeled latency for deep_search = 15s (with default_latency_seconds = 0.0 for non-tool gaps)
    cfg = LengthPenaltyConfig(
        model=ModelPricingConfig(output_tokens_per_second=100.0),
        tools=ToolPricingConfig(default_latency_seconds=0.0, latencies={"deep_search": 15.0}),
    )
    # c0(1) + deep_search(15) + c2(1) = 17.0s (beats c0(1) + c1(1) + c2(1) = 3.0s)
    assert evaluate_budget(graph, cfg).time == pytest.approx(17.0)


def test_checkpoint_restore_preserves_prefix_cost_and_excludes_downtime():
    b = _TraceBuilder(agent_start=1.0)
    first = b.add_turn(b.add_user(None), input_tokens=100, output_tokens=10, start=1.0, end=2.0)
    second = b.add_turn(first, input_tokens=130, output_tokens=20, start=5.0, end=6.0)
    b.add_turn(second, input_tokens=170, output_tokens=30, start=9.0, end=10.0)
    trace = b.build()
    uninterrupted = extract_execution_graph(trace)

    # Each restore adds 100 seconds of downtime to the remaining calls.
    for node, start, spent in [(first, 3.0, 2.0), (second, 107.0, 6.0)]:
        checkpoint = Checkpoint(id=str(node), snapshots={}, node=node, time=TimeSpan(start=start), agent_time=spent)
        trace.checkpoints.append(checkpoint)
        replies = trace.nodes[node + 1 :]
        retries = [call.model_copy(deep=True) for call in trace.calls if call.node is not None and call.node > node]
        trace.rewind(checkpoint)
        checkpoint.restored = True
        trace.timing.agent.start = start + 100.0
        trace.nodes.extend(replies)
        for call in retries:
            call.time.start += 100.0
            call.time.end += 100.0
            trace.calls.append(call)

        assert extract_execution_graph(trace) == uninterrupted


def test_checkpoint_freezes_held_vs_upload_and_restore_edge_cases():
    # 1. Non-restored checkpoint prefers `held` (actual VM pause) over `time.end` (async upload).
    b = _TraceBuilder(agent_start=1.0, agent_end=25.0)
    c0 = b.add_turn(b.add_user(None), input_tokens=100, output_tokens=100, start=1.0, end=2.0)
    b.add_turn(c0, input_tokens=120, output_tokens=100, start=22.0, end=23.0)
    # VM was paused for 3s [5.0, 8.0], while async durability upload finished at 20.0.
    b.checkpoints.append(Checkpoint(id="async-upload", snapshots={}, time=TimeSpan(start=5.0, end=20.0), held=3.0))
    graph = extract_execution_graph(b.build())
    assert graph.edges[0].actual_gap_s == pytest.approx(17.0)  # (22 - 2) - 3 = 17s

    # 2. Scoring-stage restore leaves agent.start == 0.0; earlier restore still excludes downtime via `following`.
    b2 = _TraceBuilder(agent_start=0.0, agent_end=0.0)
    t0 = b2.add_turn(b2.add_user(None), input_tokens=100, output_tokens=10, start=1.0, end=2.0)
    b2.add_turn(t0, input_tokens=130, output_tokens=20, start=105.0, end=106.0)
    b2.checkpoints.append(
        Checkpoint(id="r0", snapshots={}, node=t0, time=TimeSpan(start=3.0), agent_time=2.0, restored=True)
    )
    b2.checkpoints.append(Checkpoint(id="s1", snapshots={}, node=t0 + 1, time=TimeSpan(start=107.0), agent_time=6.0))
    graph2 = extract_execution_graph(b2.build())
    assert graph2.edges[0].actual_gap_s == pytest.approx(3.0)  # (105 - 2) - (103 - 3) = 3s

    # 3. Missing/smaller following.agent_time never overshoots following.time.start.
    b3 = _TraceBuilder(agent_start=207.0, agent_end=215.0)
    n0 = b3.add_turn(b3.add_user(None), input_tokens=100, output_tokens=10, start=1.0, end=2.0)
    n1 = b3.add_turn(n0, input_tokens=130, output_tokens=20, start=105.0, end=106.0)
    b3.add_turn(n1, input_tokens=170, output_tokens=30, start=112.0, end=113.0)
    b3.checkpoints.append(
        Checkpoint(id="r0", snapshots={}, node=n0, time=TimeSpan(start=3.0), agent_time=5.0, restored=True)
    )
    b3.checkpoints.append(Checkpoint(id="legacy", snapshots={}, node=n1, time=TimeSpan(start=107.0), agent_time=0.0))
    graph3 = extract_execution_graph(b3.build())
    # Gap [106, 112] is only overlapped by [106, 107] (not past 107.0) -> 5.0s preserved.
    assert graph3.edges[1].actual_gap_s == pytest.approx(5.0)


def test_checkpoint_freeze_subtraction_and_trailing_timeout_tool():
    """Actual gaps subtract VM checkpoint freeze overlaps, and a hung leaf tool call counts
    its trailing duration up to timing.agent.end."""
    b = _TraceBuilder(agent_start=0.0, agent_end=50.0)
    u = b.add_user(None)
    c0 = b.add_turn(
        u,
        input_tokens=100,
        output_tokens=100,
        start=1.0,
        end=2.0,
        tool_calls=[ToolCall(id="tc1", name="bash", arguments='{"cmd":"echo hi"}')],
    )
    t0 = b.add_tool_result(c0, "tc1", "bash")
    # Gap [2.0, 22.0] = 20s, but sandbox was frozen for 12s during [5.0, 17.0] -> true tool time = 8s!
    b.checkpoints.append(Checkpoint(id="ckpt1", snapshots={}, time=TimeSpan(start=5.0, end=17.0), held=12.0))
    # Turn 1 emits a hung tool call at 23.0 and agent times out at 50.0 -> trailing gap = 27s!
    b.add_turn(
        t0,
        input_tokens=150,
        output_tokens=100,
        start=22.0,
        end=23.0,
        tool_calls=[ToolCall(id="tc2", name="bash", arguments='{"cmd":"sleep 999"}')],
    )

    cfg = LengthPenaltyConfig(model=ModelPricingConfig(output_tokens_per_second=100.0))
    budget = evaluate_budget(extract_execution_graph(b.build()), cfg)
    # Model: 1 + 1 = 2s; turn 0 gap: 8s; trailing hung tool: 27s -> 37.0s
    assert budget.time == pytest.approx(37.0)


def test_grpo_stamps_budget_cost_and_time_on_trace_heads():
    """GRPO records evaluated budget_cost and budget_time on each scored trace head."""
    b1 = _TraceBuilder()
    u1 = b1.add_user(None)
    b1.add_turn(u1, input_tokens=1000, output_tokens=100, start=1.0, end=2.0)

    b2 = _TraceBuilder()
    u2 = b2.add_user(None)
    b2.add_turn(u2, input_tokens=1000, output_tokens=400, start=1.0, end=5.0)

    t1 = b1.build(reward=1.0)
    t2 = b2.build(reward=0.0)
    ep1 = vf.Episode(task=t1.task, traces=[t1], ok=True)
    ep2 = vf.Episode(task=t2.task, traces=[t2], ok=True)

    cfg = LengthPenaltyConfig(
        lambda_cost=10.0,
        lambda_time=0.05,
        model=ModelPricingConfig(
            input_cost_per_million=1.0,
            output_cost_per_million=10.0,
            overhead_seconds=0.5,
            output_tokens_per_second=100.0,
        ),
    )
    heads = [episode_head(ep1), episode_head(ep2)]
    asyncio.run(GRPOAlgorithm(GRPOAlgoConfig(length_penalty=cfg), clients=None).score_group(heads))

    assert trace_budget_cost(heads[0].traces[0]) == pytest.approx(0.002)
    assert trace_budget_time(heads[0].traces[0]) == pytest.approx(1.5)
    assert trace_shaped_reward(heads[0].traces[0]) == pytest.approx(1.0 - (10.0 * 0.002 + 0.05 * 1.5))

    assert trace_budget_cost(heads[1].traces[0]) == pytest.approx(0.005)
    assert trace_budget_time(heads[1].traces[0]) == pytest.approx(4.5)
    assert trace_shaped_reward(heads[1].traces[0]) == pytest.approx(0.0 - (10.0 * 0.005 + 0.05 * 4.5))


def test_forked_subagents_with_and_without_semantic_parents():
    """Forked subagents inherit the parent's physical KV prefix (getting cached input pricing),
    and run in parallel without sibling wall-clock pollution even when semantic_parents are absent."""
    # Case 1: Unlinked physical fork (e.g. Claude Code / Codex forked subagents, NO semantic_parents).
    # Parent p0 calls fork_agents -> F1 and F2 both physically branch off p0 (via UserMessage fork
    # prompt), while p1 continues p0 via a matching ToolMessage round-trip.
    b = _TraceBuilder()
    u0 = b.add_user(None)
    p0 = b.add_turn(
        u0,
        input_tokens=1000,
        output_tokens=100,
        start=0.0,
        end=2.0,
        tool_calls=[ToolCall(id="tc_fork", name="fork_subagents", arguments="{}")],
    )
    # F1 forks off p0 (inherited 1100 cached tokens + 200 new fork-prompt tokens).
    f1_prompt = b.add_user(p0, "fork task 1")
    b.add_turn(f1_prompt, input_tokens=1300, output_tokens=300, start=2.2, end=8.0)  # modeled 3.0s
    # F2 forks off p0 in parallel (inherited 1100 cached + 100 new).
    f2_prompt = b.add_user(p0, "fork task 2")
    b.add_turn(f2_prompt, input_tokens=1200, output_tokens=600, start=2.3, end=10.0)  # modeled 6.0s
    # Parent p1 resumes via ToolMessage answering tc_fork (post_join_tail = 0.2s).
    t_fork = b.add_tool_result(p0, "tc_fork", "fork_subagents")
    b.add_turn(t_fork, input_tokens=1400, output_tokens=100, start=10.2, end=11.0)  # modeled 1.0s

    graph = extract_execution_graph(b.build())
    # Verify KV-cache prefix split: F1, F2, and p1 all reuse p0's 1100 tokens as cached input!
    assert (graph.calls[1].cached_input_tokens, graph.calls[1].uncached_input_tokens) == (1100, 200)
    assert (graph.calls[2].cached_input_tokens, graph.calls[2].uncached_input_tokens) == (1100, 100)
    assert (graph.calls[3].cached_input_tokens, graph.calls[3].uncached_input_tokens) == (1100, 300)

    cfg = LengthPenaltyConfig(
        model=ModelPricingConfig(
            input_cost_per_million=10.0,
            cached_input_cost_per_million=1.0,
            output_cost_per_million=0.0,
            output_tokens_per_second=100.0,
        )
    )
    budget = evaluate_budget(graph, cfg)
    # Time: p0(1.0) + max(0.2 + F1(3.0), 0.3 + F2(6.0)) + post_join(0.2) + p1(1.0) = 1.0 + 6.3 + 0.2 + 1.0 = 8.5s
    assert budget.time == pytest.approx(8.5)
    # Cost: uncached=(1000+200+100+300)=1600 @ $10/M ($0.016) + cached=(1100*3)=3300 @ $1/M ($0.0033) = $0.0193
    assert budget.cost == pytest.approx(0.0193)

    # Case 2: Unlinked fire-and-forget forked subagent (no later parent turn after F1 ends).
    b2 = _TraceBuilder()
    u2 = b2.add_user(None)
    p0_2 = b2.add_turn(
        u2,
        input_tokens=1000,
        output_tokens=100,
        start=0.0,
        end=2.0,
        tool_calls=[ToolCall(id="tc_async_fork", name="spawn_fork", arguments="{}")],
    )
    t_async = b2.add_tool_result(p0_2, "tc_async_fork", "spawn_fork")
    b2.add_turn(t_async, input_tokens=1200, output_tokens=100, start=2.5, end=4.0)  # parent finishes at t=4.0
    f_prompt = b2.add_user(p0_2, "background fork")
    b2.add_turn(f_prompt, input_tokens=1300, output_tokens=500, start=2.2, end=12.0)  # finishes AFTER parent
    budget2 = evaluate_budget(extract_execution_graph(b2.build()), cfg)
    # Parent path: p0(1.0) + 0.5 + p1(1.0) = 2.5s; Fork path: p0(1.0) + 0.2 + F(5.0) = 6.2s -> parallel max = 6.2s
    assert budget2.time == pytest.approx(6.2)


def test_unlinked_bash_compaction_with_retries_and_subagent_compaction():
    """Unlinked bash-style compaction attempts branching off the same turn chain sequentially
    (with KV-cache hits from the pre-compaction turn), followed by fresh uncached post-compaction
    context; compaction inside a subagent stays on the subagent's causal chain."""
    # Case 1: Bash-style unlinked compaction with 2 attempts (C1 rejected, C2 accepted) + fresh root v.
    b = _TraceBuilder()
    u = b.add_user(None)
    t0 = b.add_turn(u, input_tokens=1000, output_tokens=200, start=0.0, end=2.0)  # modeled 2.0s, total=1200
    # C1 branches physically off t0 via UserMessage(CHECKPOINT_COMPACTION_PROMPT), rejected.
    cp1_prompt = b.add_user(t0, "summarize history")
    b.add_turn(cp1_prompt, input_tokens=1300, output_tokens=100, start=2.1, end=3.5)  # modeled 1.0s
    # C2 resamples off t0 after C1 ends (non-overlapping!), accepted.
    cp2_prompt = b.add_user(t0, "summarize history")
    b.add_turn(cp2_prompt, input_tokens=1300, output_tokens=200, start=3.6, end=5.5)  # modeled 2.0s
    # Post-compaction turn v starts from a brand-new root (phys_prev=None).
    v_root = b.add_user(None, "compacted summary")
    b.add_turn(v_root, input_tokens=400, output_tokens=100, start=5.6, end=7.0)  # modeled 1.0s

    graph = extract_execution_graph(b.build())
    # C1 and C2 both get 1200 cached tokens from t0; v gets 0 cached tokens (fresh compacted context).
    assert (graph.calls[1].cached_input_tokens, graph.calls[1].uncached_input_tokens) == (1200, 100)
    assert (graph.calls[2].cached_input_tokens, graph.calls[2].uncached_input_tokens) == (1200, 100)
    assert (graph.calls[3].cached_input_tokens, graph.calls[3].uncached_input_tokens) == (0, 400)
    # Chain is strictly sequential: t0 -> C1 -> C2 -> v
    assert [(e.src, e.dst) for e in graph.edges] == [(0, 1), (1, 2), (2, 3)]

    cfg = LengthPenaltyConfig(
        model=ModelPricingConfig(output_tokens_per_second=100.0),
        tools=ToolPricingConfig(default_latency_seconds=0.0),
    )
    # Sequential time: 2.0 + 1.0 + 2.0 + 1.0 = 6.0s (NOT parallel!)
    assert evaluate_budget(graph, cfg).time == pytest.approx(6.0)

    # Case 2: Compaction inside a subagent (explicit semantic_parents).
    b2 = _TraceBuilder()
    u2 = b2.add_user(None)
    p0 = b2.add_turn(
        u2,
        input_tokens=500,
        output_tokens=100,
        start=0.0,
        end=2.0,
        tool_calls=[ToolCall(id="tc_sub", name="ipython", arguments="{}")],
    )
    s_root = b2.add_user(None, "subagent task")
    s0 = b2.add_turn(
        s_root,
        input_tokens=500,
        output_tokens=200,
        start=2.5,
        end=5.0,
        links=[(p0, "subagent_call")],
    )
    s_att_prompt = b2.add_user(s0, "compact")
    s_att = b2.add_turn(
        s_att_prompt,
        input_tokens=800,
        output_tokens=100,
        start=5.1,
        end=7.0,
        links=[(s0, "compaction_attempt")],
    )
    s1_root = b2.add_user(None, "subagent compacted summary")
    s1 = b2.add_turn(
        s1_root,
        input_tokens=300,
        output_tokens=300,
        start=7.1,
        end=10.0,
        links=[(s_att, "compaction")],
    )
    t_sub = b2.add_tool_result(p0, "tc_sub", "ipython")
    b2.add_turn(
        t_sub,
        input_tokens=700,
        output_tokens=100,
        start=10.2,
        end=11.0,
        links=[(p0, "continuation"), (s1, "subagent_return")],
    )
    budget2 = evaluate_budget(extract_execution_graph(b2.build()), cfg)
    # Critical path: p0(1.0) -> s0(2.0) -> s_att(1.0) -> s1(3.0) -> p1(1.0) = 8.0s
    assert budget2.time == pytest.approx(8.0)


def test_cancelled_async_subagent_pays_cost_without_inflating_total_time():
    """A background async subagent terminated by subagent_cancel still pays its full token cost,
    but its dangling cancelled leaf does not inflate total_time past the parent's finish time."""
    b = _TraceBuilder()
    u = b.add_user(None)
    p0 = b.add_turn(
        u,
        input_tokens=500,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="tc_bg", name="ipython", arguments="{}")],
    )
    t0 = b.add_tool_result(p0, "tc_bg", "ipython")
    # Async subagent S1 ran a huge call (2000 output tokens -> modeled 20.0s) before being cancelled.
    s_u = b.add_user(None, "bg research")
    s1 = b.add_turn(
        s_u,
        input_tokens=1000,
        output_tokens=2000,
        start=1.2,
        end=3.0,
        links=[(p0, "subagent_call")],
    )
    # Parent finishes quickly at p1 and cancels S1.
    p1 = b.add_turn(
        t0,
        input_tokens=600,
        output_tokens=100,
        start=1.5,
        end=2.5,
        links=[(p0, "continuation")],
    )
    b.nodes[s1].semantic_parents.append(vf.ParentLink(node=p1, type="subagent_cancel"))

    cfg = LengthPenaltyConfig(
        model=ModelPricingConfig(
            input_cost_per_million=0.0,
            output_cost_per_million=10.0,
            output_tokens_per_second=100.0,
        )
    )
    graph = extract_execution_graph(b.build())
    assert graph.calls[1].is_cancelled is True
    assert graph.calls[0].is_cancelled is False
    assert graph.calls[2].is_cancelled is False

    budget = evaluate_budget(graph, cfg)
    # Cost includes S1's 2000 output tokens: (100 + 2000 + 100) * $10/M = $0.022
    assert budget.cost == pytest.approx(0.022)
    # Time follows the non-cancelled parent only: p0(1.0) + gap(0.5) + p1(1.0) = 2.5s (NOT 21.2s!)
    assert budget.time == pytest.approx(2.5)


def test_subagent_turn_with_sibling_modeled_tool_and_harness_join_local_work():
    """On a subagent_wait_overlap turn, explicit modeled latencies on parallel sibling tools
    (or harness-reported pre-await local CPU duration) lower-bound the parent edge without
    letting default_latency_seconds override an in-trace subagent."""
    # Case 1: Parent emits subagent + parallel web_search(latency=10s); subagent only takes 3s.
    b = _TraceBuilder()
    u = b.add_user(None)
    p0 = b.add_turn(
        u,
        input_tokens=500,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[
            ToolCall(id="tc_sub", name="subagent", arguments="{}"),
            ToolCall(id="tc_web", name="web_search", arguments="{}"),
        ],
    )
    s_u = b.add_user(None, "sub")
    s1 = b.add_turn(
        s_u,
        input_tokens=300,
        output_tokens=300,
        start=1.1,
        end=4.0,
        links=[(p0, "subagent_call")],
    )
    t_sub = b.add_tool_result(p0, "tc_sub", "subagent")
    t_web = b.add_tool_result(t_sub, "tc_web", "web_search")
    b.add_turn(
        t_web,
        input_tokens=700,
        output_tokens=100,
        start=4.2,
        end=5.0,
        links=[(p0, "continuation"), (s1, "subagent_return")],
    )
    cfg = LengthPenaltyConfig(
        model=ModelPricingConfig(output_tokens_per_second=100.0),
        tools=ToolPricingConfig(latencies={"web_search": 10.0}),
    )
    budget = evaluate_budget(extract_execution_graph(b.build()), cfg)
    # p0(1.0) + max(web_search=10.0, 0.1 + s1(3.0) + 0.2) + p1(1.0) = 12.0s
    assert budget.time == pytest.approx(12.0)

    # Pure default_latency_seconds does NOT override an in-trace subagent when no explicit latency exists.
    cfg_default = LengthPenaltyConfig(
        model=ModelPricingConfig(output_tokens_per_second=100.0),
        tools=ToolPricingConfig(default_latency_seconds=8.0),
    )
    budget_default = evaluate_budget(extract_execution_graph(b.build()), cfg_default)
    # Pure modeled mode drops wall-clock gaps -> p0(1.0) + s1(3.0) + p1(1.0) = 5.0s (not floored to 8.0s!)
    assert budget_default.time == pytest.approx(5.0)

    # Case 2: Async join turn where harness reports 5.0s of local ipython CPU work before await.
    b2 = _TraceBuilder()
    u2 = b2.add_user(None)
    p0_2 = b2.add_turn(
        u2,
        input_tokens=500,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="tc_spawn", name="ipython", arguments="{}")],
    )
    s_u2 = b2.add_user(None, "async sub")
    s1_2 = b2.add_turn(
        s_u2,
        input_tokens=300,
        output_tokens=400,
        start=1.2,
        end=10.0,
        links=[(p0_2, "subagent_call")],
    )
    t_spawn = b2.add_tool_result(p0_2, "tc_spawn", "ipython")
    p1_2 = b2.add_turn(
        t_spawn,
        input_tokens=600,
        output_tokens=100,
        start=1.5,
        end=2.5,
        tool_calls=[ToolCall(id="tc_join", name="ipython", arguments="{}")],
        links=[(p0_2, "continuation")],
    )
    t_join = b2.add_tool_result(p1_2, "tc_join", "ipython")
    b2.add_turn(
        t_join,
        input_tokens=800,
        output_tokens=100,
        start=10.2,
        end=11.0,
        links=[(p1_2, "continuation"), (s1_2, "subagent_return")],
    )
    trace2 = b2.build()
    trace2.info[TOOL_EVENTS_INFO_KEY] = [
        {"tool_call_id": "tc_join", "kind": "ipython", "latency_s": 5.0},
    ]
    cfg_plain = LengthPenaltyConfig(model=ModelPricingConfig(output_tokens_per_second=100.0))
    budget2 = evaluate_budget(extract_execution_graph(trace2), cfg_plain)
    # Parent path: p0(1.0) + 0.5 + p1(1.0) + local_cpu(5.0) = 7.5s
    # Subagent path: p0(1.0) + 0.2 + s1(4.0) + post_join(0.2) = 5.4s
    # Critical path waits on local CPU work (7.5s > 5.4s): 7.5 + p2(1.0) = 8.5s!
    assert budget2.time == pytest.approx(8.5)


def test_peer_to_peer_multi_agent_message_exchange():
    """Concurrent peer agents communicating via agent_message run in parallel without
    wall-clock containment falsely nesting one peer under another."""
    b = _TraceBuilder()
    # Peer A runs a0 -> a1 -> a2; Peer B runs concurrently b0 -> b1.
    # a0 sends agent_message to b1; b1 replies via agent_message to a2.
    ua = b.add_user(None, "peer A task")
    a0 = b.add_turn(ua, input_tokens=500, output_tokens=200, start=0.0, end=2.0)  # modeled 2.0s
    ub = b.add_user(None, "peer B task")
    b0 = b.add_turn(ub, input_tokens=500, output_tokens=500, start=2.1, end=5.0)  # modeled 5.0s (starts AFTER a0!)
    a1 = b.add_turn(a0, input_tokens=800, output_tokens=100, start=2.2, end=3.5, links=[(a0, "continuation")])  # 1.0s
    # b1 waits on b0 and a0's message (already delivered before b0 ended -> b0 -> b1 keeps gap 0.2s)
    b1 = b.add_turn(
        b0,
        input_tokens=1200,
        output_tokens=400,
        start=5.2,
        end=9.0,
        links=[(b0, "continuation"), (a0, "agent_message")],
    )  # modeled 4.0s
    # a2 blocks waiting on b1's reply (post_join_tail = 0.3s)
    b.add_turn(
        a1,
        input_tokens=1000,
        output_tokens=100,
        start=9.3,
        end=10.5,
        links=[(a1, "continuation"), (b1, "agent_message")],
    )  # modeled 1.0s

    cfg = LengthPenaltyConfig(
        model=ModelPricingConfig(
            input_cost_per_million=0.0,
            output_cost_per_million=10.0,
            output_tokens_per_second=100.0,
        )
    )
    graph = extract_execution_graph(b.build())
    # Peer B's root b0 must NOT be attached as a child of a0 (no incoming edge into b0!)
    assert not any(e.dst == 1 for e in graph.edges)

    budget = evaluate_budget(graph, cfg)
    # Critical path: b0(5.0) + gap(0.2) + b1(4.0) + post_join(0.3) + a2(1.0) = 10.5s
    assert budget.time == pytest.approx(10.5)
    # Total cost sums all 5 calls across both peers: (200+500+100+400+100)=1300 @ $10/M = $0.013
    assert budget.cost == pytest.approx(0.013)


def test_trace_level_metered_resource_cost_does_not_perturb_turn_latency():
    """Harness-metered trace-level resource charges (e.g. sandbox GPU-seconds, including unawaited
    background jobs) bill cleanly into tool_cost without affecting turn latency or trailing tools."""
    b = _TraceBuilder(agent_start=0.0, agent_end=25.0)
    u = b.add_user(None)
    c0 = b.add_turn(
        u,
        input_tokens=500,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="tc0", name="web_search", arguments="{}")],
    )
    t0 = b.add_tool_result(c0, "tc0", "web_search")
    # Leaf final answer at t=4.0 (no tools on leaf; agent_end is 25.0).
    b.add_turn(t0, input_tokens=700, output_tokens=100, start=3.0, end=4.0)
    trace = b.build()
    # Harness meters 40.0 GPU-seconds across the rollout (no call target -> trace-level).
    trace.info[TOOL_EVENTS_INFO_KEY] = [
        {"kind": "gpu_h100_second", "count": 40.0, "cost": 0.04},
    ]

    graph = extract_execution_graph(trace)
    assert len(graph.trace_tools) == 1
    assert not any(e.dst is None for e in graph.edges)

    # Harness-reported cost is used by default; web_search keeps its modeled 1.5s latency (not actual 2.0s!).
    cfg = LengthPenaltyConfig(
        model=ModelPricingConfig(
            input_cost_per_million=0.0, output_cost_per_million=0.0, output_tokens_per_second=100.0
        ),
        tools=ToolPricingConfig(latencies={"web_search": 1.5}),
    )
    budget = evaluate_budget(graph, cfg)
    assert budget.cost == pytest.approx(0.04)
    assert budget.time == pytest.approx(3.5)  # c0(1.0) + web_search(1.5) + c1(1.0)

    # Live TOML override tools.costs["gpu_h100_second"] overrides harness cost cleanly.
    cfg_live = LengthPenaltyConfig(
        model=ModelPricingConfig(
            input_cost_per_million=0.0, output_cost_per_million=0.0, output_tokens_per_second=100.0
        ),
        tools=ToolPricingConfig(costs={"gpu_h100_second": 0.002}, latencies={"web_search": 1.5}),
    )
    assert evaluate_budget(graph, cfg_live).cost == pytest.approx(0.08)

    # Even with zero selected model calls, trace-level metered resource cost is preserved.
    empty_trace = _TraceBuilder().build()
    empty_trace.info[TOOL_EVENTS_INFO_KEY] = [{"kind": "gpu_h100_second", "count": 40.0}]
    empty_graph = extract_execution_graph(empty_trace)
    assert evaluate_budget(empty_graph, cfg_live).cost == pytest.approx(0.08)


def test_expanded_async_tool_and_terminal_background_await_and_fork_across_compaction():
    """Regression tests for expanded async tool calls, terminal background-job awaits, and
    unlinked forks joining after an unlinked compaction boundary."""
    # 1. Expanded async tool_call_id (two ToolEvents for one async tool_call_id).
    b = _TraceBuilder()
    u = b.add_user(None)
    c0 = b.add_turn(
        u,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="async_exp", name="ipython", arguments="{}")],
    )
    c1 = b.add_turn(c0, input_tokens=150, output_tokens=100, start=1.2, end=2.2)
    t_async = b.add_tool_result(c1, "async_exp", "ipython")
    b.add_turn(t_async, input_tokens=200, output_tokens=100, start=10.0, end=11.0)
    trace = b.build()
    trace.info[TOOL_EVENTS_INFO_KEY] = [
        {"tool_call_id": "async_exp", "kind": "step_a", "latency_s": 2.0},
        {"tool_call_id": "async_exp", "kind": "step_b", "latency_s": 9.0},
    ]
    cfg = LengthPenaltyConfig(
        model=ModelPricingConfig(output_tokens_per_second=100.0),
        tools=ToolPricingConfig(default_latency_seconds=0.0),
    )
    # Neither step_a nor step_b blocks c0 -> c1; async edge c0 -> c2 uses max(2.0, 9.0) = 9.0s!
    # Critical path: c0(1.0) + max(9.0, c1(1.0)) + c2(1.0) = 11.0s (not 1.0+9.0+1.0+1.0=12.0s and not 4.0s!)
    assert evaluate_budget(extract_execution_graph(trace), cfg).time == pytest.approx(11.0)

    # 2. Terminal leaf call awaiting a background job launched on an earlier turn.
    b2 = _TraceBuilder(agent_start=0.0, agent_end=25.0)
    u2 = b2.add_user(None)
    l0 = b2.add_turn(
        u2,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="tc_start", name="start_bg", arguments="{}")],
    )
    tl0 = b2.add_tool_result(l0, "tc_start", "start_bg")
    b2.add_turn(
        tl0,
        input_tokens=150,
        output_tokens=100,
        start=1.2,
        end=2.2,
        tool_calls=[ToolCall(id="tc_wait", name="wait_bg", arguments="{}")],
    )
    trace2 = b2.build()
    trace2.info[TOOL_EVENTS_INFO_KEY] = [
        {"tool_call_id": "tc_start", "kind": "start_bg", "latency_s": 0.2, "job_id": "bg1"},
        {"tool_call_id": "tc_wait", "kind": "wait_bg", "awaits_job_id": "bg1", "job_duration_s": 18.0},
    ]
    # Launcher l0(1.0) + job_duration_s(18.0) = 19.0s (beats l0(1.0)+0.2+l1(1.0)=2.2s)
    assert evaluate_budget(extract_execution_graph(trace2), cfg).time == pytest.approx(19.0)

    # 3. Unlinked async fork spanning across an unlinked compaction boundary.
    b3 = _TraceBuilder()
    u3 = b3.add_user(None)
    p0 = b3.add_turn(
        u3,
        input_tokens=500,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="tc_f", name="spawn_fork", arguments="{}")],
    )
    # Fork F1 branches off p0 and runs long (modeled 8.0s, ends at t=12.0).
    f_u = b3.add_user(p0, "fork task")
    b3.add_turn(f_u, input_tokens=600, output_tokens=800, start=1.2, end=12.0)
    # Parent continues via ToolMessage to p1 (ends at t=3.0), then compacts to fresh root p2 (starts at t=12.5).
    tf = b3.add_tool_result(p0, "tc_f", "spawn_fork")
    b3.add_turn(tf, input_tokens=600, output_tokens=100, start=1.5, end=3.0)
    p2_root = b3.add_user(None, "compacted summary with fork result")
    b3.add_turn(p2_root, input_tokens=300, output_tokens=100, start=12.5, end=13.5)
    # Because compaction p1 -> p2 merges before fork-join resolution, F1 attaches its return edge to p2!
    # Critical path: p0(1.0) + F1(8.0) + p2(1.0) = 10.0s (NOT max(p0+F1=9.0, p0+p1+p2=3.0) = 9.0s!)
    assert evaluate_budget(extract_execution_graph(b3.build()), cfg).time == pytest.approx(10.0)


def test_overlapping_unlinked_continuations_physical_fork_preservation_and_cancelled_leaf_await():
    """Regression tests for:
    1. Pass 3a rebuilt chains not orphaning a later overlapping continuation.
    2. Pass 3a not extending a physical fork chain before Pass 3b resolves its parent join.
    3. Cancelled subagent leaf awaiting a non-cancelled launcher's background job not inflating time.
    """
    cfg = LengthPenaltyConfig(
        model=ModelPricingConfig(output_tokens_per_second=100.0),
        tools=ToolPricingConfig(default_latency_seconds=0.0),
    )

    # 1. Rebuilt chain [A, B] must not orphan later overlapping continuation C (starts after A ended).
    b1 = _TraceBuilder()
    u_a = b1.add_user(None, "A")
    b1.add_turn(u_a, input_tokens=100, output_tokens=200, start=0.0, end=10.0)  # A: 2.0s model
    u_b = b1.add_user(None, "B")
    b1.add_turn(u_b, input_tokens=100, output_tokens=100, start=12.0, end=30.0)  # B: 1.0s model
    u_c = b1.add_user(None, "C")
    b1.add_turn(u_c, input_tokens=100, output_tokens=500, start=15.0, end=25.0)  # C: 5.0s model
    # C must link after A (not become a disconnected root at t=0):
    # Critical path: A(2.0) + C(5.0) = 7.0s (would be 5.0s if C were orphaned!).
    assert evaluate_budget(extract_execution_graph(b1.build()), cfg).time == pytest.approx(7.0)

    # 2. Pass 3a must not append an unlinked chain onto a physical fork before its join return resolves.
    b2 = _TraceBuilder()
    u2 = b2.add_user(None)
    p0 = b2.add_turn(
        u2,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="tc_f", name="fork", arguments="{}")],
    )
    # Physical fork F runs [1.2, 5.0] (4.0s model).
    f_u = b2.add_user(p0, "fork")
    b2.add_turn(f_u, input_tokens=100, output_tokens=400, start=1.2, end=5.0)
    # Parent resumes via ToolMessage at p1 [1.5, 3.0], then joins at p2 [10.0, 11.0] (1.0s model).
    tf = b2.add_tool_result(p0, "tc_f", "fork")
    p1 = b2.add_turn(tf, input_tokens=100, output_tokens=100, start=1.5, end=3.0)
    u_p2 = b2.add_user(p1, "continue")
    b2.add_turn(u_p2, input_tokens=100, output_tokens=100, start=10.0, end=11.0)
    # Unlinked stray chain X runs [6.0, 20.0] (starts after F ended at 5.0, ends after p2 started at 10.0).
    u_x = b2.add_user(None, "stray")
    b2.add_turn(u_x, input_tokens=100, output_tokens=100, start=6.0, end=20.0)
    # F must NOT absorb X; F (1) joins cleanly to p2 (4) and X (3) stays unattached!
    # (Calls sorted by start time: 0=p0, 1=F[1.2], 2=p1[1.5], 3=X[6.0], 4=p2[10.0].)
    g2 = extract_execution_graph(b2.build())
    assert any(e.src == 1 and e.dst == 4 for e in g2.edges)
    assert not any(e.dst == 3 for e in g2.edges)

    # 3. Cancelled subagent leaf awaiting a non-cancelled launcher's background job must NOT inflate time.
    b3 = _TraceBuilder(agent_start=0.0, agent_end=50.0)
    u3 = b3.add_user(None)
    l0 = b3.add_turn(
        u3,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="tc_bg", name="launch_bg", arguments="{}")],
    )
    # Cancelled subagent leaf awaits bg1 (launched by non-cancelled l0) with huge job_duration_s=40.0.
    sub_u = b3.add_user(l0, "subagent")
    sub_leaf = b3.add_turn(
        sub_u,
        input_tokens=100,
        output_tokens=100,
        start=1.2,
        end=2.0,
        tool_calls=[ToolCall(id="tc_await", name="await_bg", arguments="{}")],
    )
    # Main parent finishes cleanly at t=2.5 (1.0s model) and cancels sub_leaf.
    t_main = b3.add_tool_result(l0, "tc_bg", "launch_bg")
    main_end = b3.add_turn(t_main, input_tokens=100, output_tokens=100, start=1.5, end=2.5)
    b3.nodes[sub_leaf].semantic_parents.append(vf.ParentLink(node=main_end, type="subagent_cancel"))
    trace3 = b3.build()
    trace3.info[TOOL_EVENTS_INFO_KEY] = [
        {"tool_call_id": "tc_bg", "kind": "launch_bg", "latency_s": 0.2, "job_id": "bg1"},
        {"tool_call_id": "tc_await", "kind": "await_bg", "awaits_job_id": "bg1", "job_duration_s": 40.0},
    ]
    # Main parent critical path is l0(1.0) + 0.2 + main(1.0) = 2.2s; cancelled leaf's 40s await must be ignored!
    assert evaluate_budget(extract_execution_graph(trace3), cfg).time == pytest.approx(2.2)


def test_physical_fork_continuation_and_unmerged_concurrent_root_preservation():
    """Regression tests for:
    1. A compaction continuation of a physical fork attaches to that fork (not an earlier chain)
       both when the fork does not join back and when the continuation ends before the parent join.
    2. Pass 3b does not attach an unlinked leftover root to an unclaimed earlier call or a
       physical-fork leaf (preserving the leaf's trailing tool latency).
    """
    # 1. Compaction continuation F2 [6.0, 8.0] after non-joining physical fork F [1.2, 5.0] attaches
    #    to F (latest finished chain, 5.0), NOT to earlier parent turn p1 [1.5, 3.0].
    b1 = _TraceBuilder()
    u1 = b1.add_user(None)
    p0 = b1.add_turn(
        u1,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="tc_f", name="fork", arguments="{}")],
    )
    f_u = b1.add_user(p0, "fork")
    b1.add_turn(f_u, input_tokens=100, output_tokens=200, start=1.2, end=5.0)  # call 1 (F)
    tf = b1.add_tool_result(p0, "tc_f", "fork")
    b1.add_turn(tf, input_tokens=100, output_tokens=100, start=1.5, end=3.0)  # call 2 (p1)
    u_f2 = b1.add_user(None, "fork-compacted")
    b1.add_turn(u_f2, input_tokens=100, output_tokens=300, start=6.0, end=8.0)  # call 3 (F2)
    g1 = extract_execution_graph(b1.build())
    # Calls sorted by start time: 0=p0, 1=F[1.2], 2=p1[1.5], 3=F2[6.0].
    assert any(e.src == 1 and e.dst == 3 for e in g1.edges)
    assert not any(e.src == 2 and e.dst == 3 for e in g1.edges)

    # 2. Leftover unlinked chain X [6.0, 20.0] that cannot merge into joining physical fork F [1.2, 5.0]
    #    must stay an independent root rather than attaching to earlier parent call p1 [1.5, 3.0] or F.
    b2 = _TraceBuilder()
    u2 = b2.add_user(None)
    q0 = b2.add_turn(
        u2,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="tc_q", name="fork", arguments="{}")],
    )
    qf_u = b2.add_user(q0, "fork")
    b2.add_turn(qf_u, input_tokens=100, output_tokens=200, start=1.2, end=5.0)  # call 1 (F)
    tq = b2.add_tool_result(q0, "tc_q", "fork")
    q1 = b2.add_turn(tq, input_tokens=100, output_tokens=100, start=1.5, end=3.0)  # call 2 (q1)
    u_q2 = b2.add_user(q1, "join")
    b2.add_turn(u_q2, input_tokens=100, output_tokens=100, start=10.0, end=11.0)  # call 4 (q2)
    u_x = b2.add_user(None, "independent-root")
    b2.add_turn(u_x, input_tokens=100, output_tokens=100, start=6.0, end=20.0)  # call 3 (X)
    g2 = extract_execution_graph(b2.build())
    assert not any(e.dst == 3 for e in g2.edges)
    assert any(e.src == 1 and e.dst == 4 for e in g2.edges)


def test_default_pricing_matches_legacy_cost():
    """Default LengthPenaltyConfig emulates legacy CostLengthPenaltyConfig:
    1.0 per 1M uncached input tokens, 0.0 per 1M cached input tokens, 1.0 per 1M output tokens,
    and max_penalty = 1.0.
    """
    default_cfg = LengthPenaltyConfig()
    assert default_cfg.model.input_cost_per_million == 1.0
    assert default_cfg.model.cached_input_cost_per_million == 0.0
    assert default_cfg.model.output_cost_per_million == 1.0
    assert default_cfg.max_penalty == 1.0

    b = _TraceBuilder()
    u0 = b.add_user(None)
    # Turn 0: new_in=500, cached=0, out=100
    c0 = b.add_turn(u0, input_tokens=500, output_tokens=100, start=0.0, end=1.0)
    # Turn 1 (same prefix): total_in=750 -> cached=600, new_in=150, out=200
    u1 = b.add_user(c0, "continue")
    b.add_turn(u1, input_tokens=750, output_tokens=200, start=1.0, end=3.0)

    graph = extract_execution_graph(b.build())
    budget = evaluate_budget(graph, default_cfg)
    # (500 + 100 + 150 + 200) / 1e6 = 950 / 1e6 (cached 600 tokens ignored by default)
    assert budget.cost == pytest.approx(950 / 1e6)


def test_unlinked_parent_compaction_resume_after_physical_forks():
    """An unlinked parent compaction resume after physical forks attaches to the waiting parent
    (so Pass 3b joins every fork back into it), while a fork compacting mid-flight while sibling
    forks are still running still extends that fork.
    """
    cfg = LengthPenaltyConfig(
        model=ModelPricingConfig(output_tokens_per_second=100.0),
        tools=ToolPricingConfig(default_latency_seconds=0.0),
    )

    # 1. Parent p0 physically forks F_heavy (shorter wall-clock [1.2, 4.0], 6.0s modeled) and
    #    F_light (longer wall-clock [1.2, 5.0], 1.0s modeled), then compacts into unlinked p1 [6.0, 8.0].
    b1 = _TraceBuilder()
    u0 = b1.add_user(None)
    p0 = b1.add_turn(u0, input_tokens=100, output_tokens=100, start=0.0, end=1.0)  # call 0: 1.0s
    f1_u = b1.add_user(p0, "fork-heavy")
    b1.add_turn(f1_u, input_tokens=100, output_tokens=600, start=1.2, end=4.0)  # call 1: 6.0s
    f2_u = b1.add_user(p0, "fork-light")
    b1.add_turn(f2_u, input_tokens=100, output_tokens=100, start=1.2, end=5.0)  # call 2: 1.0s
    p1_u = b1.add_user(None, "parent-compacted-resume")
    b1.add_turn(p1_u, input_tokens=100, output_tokens=200, start=6.0, end=8.0)  # call 3: 2.0s

    g1 = extract_execution_graph(b1.build())
    # p1 (3) must depend on p0 (0) AND receive return joins from both F_heavy (1) and F_light (2).
    assert any(e.src == 0 and e.dst == 3 for e in g1.edges)
    assert any(e.src == 1 and e.dst == 3 for e in g1.edges)
    assert any(e.src == 2 and e.dst == 3 for e in g1.edges)
    # Critical path: p0(1.0) + max(F_heavy(6.0), F_light(1.0)) + p1(2.0) = 9.0s.
    assert evaluate_budget(g1, cfg).time == pytest.approx(9.0)

    # 2. F1 compacts into F1_b [5.5, 7.0] while sibling fork F2 [1.2, 6.5] is still running,
    #    then parent resumes after both finish at p1 [8.0, 9.0].
    b2 = _TraceBuilder()
    u2 = b2.add_user(None)
    q0 = b2.add_turn(u2, input_tokens=100, output_tokens=100, start=0.0, end=1.0)  # call 0: 1.0s
    qf1 = b2.add_user(q0, "f1")
    b2.add_turn(qf1, input_tokens=100, output_tokens=200, start=1.2, end=5.0)  # call 1: 2.0s
    qf2 = b2.add_user(q0, "f2")
    b2.add_turn(qf2, input_tokens=100, output_tokens=300, start=1.2, end=6.5)  # call 2: 3.0s
    qf1b = b2.add_user(None, "f1-compacted")
    b2.add_turn(qf1b, input_tokens=100, output_tokens=400, start=5.5, end=7.0)  # call 3: 4.0s
    qp1 = b2.add_user(None, "parent-resume")
    b2.add_turn(qp1, input_tokens=100, output_tokens=100, start=8.0, end=9.0)  # call 4: 1.0s

    g2 = extract_execution_graph(b2.build())
    assert any(e.src == 1 and e.dst == 3 for e in g2.edges)  # F1 -> F1_b
    assert any(e.src == 0 and e.dst == 4 for e in g2.edges)  # q0 -> parent-resume
    assert any(e.src == 3 and e.dst == 4 for e in g2.edges)  # F1_b -> parent-resume
    assert any(e.src == 2 and e.dst == 4 for e in g2.edges)  # F2 -> parent-resume
    # Critical path: q0(1.0) + max(F1(2.0)+F1_b(4.0), F2(3.0)) + p1(1.0) = 8.0s.
    assert evaluate_budget(g2, cfg).time == pytest.approx(8.0)


def test_spawned_root_trailing_tool_and_background_leaf_isolation():
    """1. A root call that spawns a subagent (or sends a cross-agent message) and then hangs on a
    trailing tool until agent_end without a next turn still bills its trailing tool latency.
    2. A fire-and-forget background subagent leaf ending on an unmodeled tool does NOT stretch
    across later parent work to rollout-wide timing.agent.end (while still honoring explicit tool
    latencies).
    """
    cfg = LengthPenaltyConfig(model=ModelPricingConfig(output_tokens_per_second=100.0))

    # 1. Root p0 spawns child c0 [1.5, 5.0] AND runs a hung bash tool until agent_end=50.0.
    b1 = _TraceBuilder(agent_start=0.0, agent_end=50.0)
    u0 = b1.add_user(None)
    p0 = b1.add_turn(
        u0,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[
            ToolCall(id="sp1", name="spawn_agent", arguments="{}"),
            ToolCall(id="b1", name="bash", arguments='{"cmd":"sleep 999"}'),
        ],
    )
    cu = b1.add_user(None, "child")
    b1.add_turn(cu, input_tokens=100, output_tokens=100, start=1.5, end=5.0, links=[(p0, "subagent_call")])
    # p0(1.0) + trailing hung bash(49.0) = 50.0s (child path is only 1.0 + 0.5 + 1.0 = 2.5s).
    assert evaluate_budget(extract_execution_graph(b1.build()), cfg).time == pytest.approx(50.0)

    # 2. Fire-and-forget background subagent ends on unmodeled bash at t=3.0 while parent runs to 100.0.
    b2 = _TraceBuilder(agent_start=0.0, agent_end=100.0)
    u2 = b2.add_user(None)
    q0 = b2.add_turn(
        u2,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="sp2", name="spawn_agent", arguments="{}")],
    )
    bg_u = b2.add_user(None, "bg")
    b2.add_turn(
        bg_u,
        input_tokens=100,
        output_tokens=100,
        start=1.5,
        end=3.0,
        tool_calls=[ToolCall(id="bg_bash", name="bash", arguments='{"cmd":"echo done"}')],
        links=[(q0, "subagent_call")],
    )
    q0_tr = b2.add_tool_result(q0, "sp2", "spawn_agent")
    # Parent finishes at t=100.0 with no trailing tool; modeled parent time = 1.0 + 0.5 + 1.0 = 2.5s.
    b2.add_turn(q0_tr, input_tokens=100, output_tokens=100, start=1.5, end=100.0)
    # Background leaf must NOT add 97s of unmodeled trailing gap to agent_end=100.0!
    assert evaluate_budget(extract_execution_graph(b2.build()), cfg).time == pytest.approx(2.5)

    # With an explicit tool latency on bash (e.g. 4.0s), the background leaf DOES count 4.0s:
    # q0(1.0) + spawn_gap(0.5) + bg(1.0) + explicit_bash(4.0) = 6.5s.
    cfg_modeled_bash = LengthPenaltyConfig(
        model=ModelPricingConfig(output_tokens_per_second=100.0),
        tools=ToolPricingConfig(latencies={"bash": 4.0}),
    )
    assert evaluate_budget(extract_execution_graph(b2.build()), cfg_modeled_bash).time == pytest.approx(6.5)

    # With default_latency_seconds enabled (e.g. 3.0s), the non-spawning background leaf's unoverridden
    # bash tool ALSO gets 3.0s modeled latency: q0(1.0) + bg(1.0) + default_bash(3.0) = 5.0s.
    cfg_default_lat = LengthPenaltyConfig(
        model=ModelPricingConfig(output_tokens_per_second=100.0),
        tools=ToolPricingConfig(default_latency_seconds=3.0),
    )
    assert evaluate_budget(extract_execution_graph(b2.build()), cfg_default_lat).time == pytest.approx(5.0)


def test_root_leaf_with_downstream_consumers_and_background_mixed_leaf_tools():
    """1. A root call with no continuation/return whose handoff is consumed by a later call
       (custom cross edge or background-job await) does not stretch an unmodeled trailing gap to
       rollout-wide timing.agent.end.
    2. A background subagent leaf with mixed explicit + unmodeled sibling tools still honors the
       explicit tool latency under actual wall-clock mode.
    """
    cfg = LengthPenaltyConfig(model=ModelPricingConfig(output_tokens_per_second=100.0))

    # 1a. Custom cross edge ("handoff") from root p0 [0, 1] to peer b0 [2, 50 = agent_end].
    b1 = _TraceBuilder(agent_start=0.0, agent_end=50.0)
    u0 = b1.add_user(None, "p0")
    p0 = b1.add_turn(
        u0,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="h1", name="handoff", arguments="{}")],
    )
    ub = b1.add_user(None, "b0")
    b1.add_turn(ub, input_tokens=100, output_tokens=200, start=2.0, end=50.0, links=[(p0, "handoff")])
    # p0(1.0) + 0 + b0(2.0) = 3.0s (NOT p0(1.0) + 49.0 = 50.0s!).
    assert evaluate_budget(extract_execution_graph(b1.build()), cfg).time == pytest.approx(3.0)

    # 1b. Root p0 [0, 1] launches background job bg1 (no continuation on p0); peer c0 [2, 3]
    #     terminally awaits bg1 with job_duration_s=12.0 while agent_end=50.0.
    b2 = _TraceBuilder(agent_start=0.0, agent_end=50.0)
    u2 = b2.add_user(None, "launcher")
    b2.add_turn(
        u2,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="tc_launch", name="start_bg", arguments="{}")],
    )
    uc = b2.add_user(None, "awaiter")
    b2.add_turn(
        uc,
        input_tokens=100,
        output_tokens=100,
        start=2.0,
        end=3.0,
        tool_calls=[ToolCall(id="tc_wait", name="wait_bg", arguments="{}")],
    )
    t2 = b2.build()
    t2.info[TOOL_EVENTS_INFO_KEY] = [
        {"tool_call_id": "tc_launch", "kind": "start_bg", "job_id": "bg1"},
        {"tool_call_id": "tc_wait", "kind": "wait_bg", "awaits_job_id": "bg1", "job_duration_s": 12.0},
    ]
    # Critical path: p0(1.0) + bg1(12.0) = 13.0s (NOT p0(1.0) + 49.0 = 50.0s!).
    assert evaluate_budget(extract_execution_graph(t2), cfg).time == pytest.approx(13.0)

    # 2. Background subagent leaf with one explicit tool (4.0s) and one unmodeled sibling tool.
    b3 = _TraceBuilder(agent_start=0.0, agent_end=100.0)
    u3 = b3.add_user(None)
    q0 = b3.add_turn(
        u3,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="sp3", name="spawn_agent", arguments="{}")],
    )
    bg_u = b3.add_user(None, "bg")
    b3.add_turn(
        bg_u,
        input_tokens=100,
        output_tokens=100,
        start=1.5,
        end=3.0,
        tool_calls=[
            ToolCall(id="bg_a", name="web_search", arguments="{}"),
            ToolCall(id="bg_b", name="bash", arguments="{}"),
        ],
        links=[(q0, "subagent_call")],
    )
    q0_tr = b3.add_tool_result(q0, "sp3", "spawn_agent")
    b3.add_turn(q0_tr, input_tokens=100, output_tokens=100, start=1.5, end=100.0)
    cfg_partial = LengthPenaltyConfig(
        model=ModelPricingConfig(output_tokens_per_second=100.0),
        tools=ToolPricingConfig(latencies={"web_search": 4.0}),
    )
    # q0(1.0) + spawn_gap(0.5) + bg(1.0) + web_search(4.0) = 6.5s (not dropped to 0.0 and not stretched to 100.0).
    assert evaluate_budget(extract_execution_graph(b3.build()), cfg_partial).time == pytest.approx(6.5)


def test_root_leaf_trailing_gap_preserved_when_descendants_finish_early():
    """Root-leaf trailing-gap suppression only fires when one of the leaf's own transitive
    descendants actually accounts for reaching timing.agent.end:
    1. A spawned subagent leaf finishing early with its own blocking tool does not zero a root's
       hung sibling tool.
    2. A downstream terminal background-job await finishing early does not zero the launcher's
       hung sibling tool.
    3. An unrelated concurrent root agent ending at agent_end does not zero this root leaf's
       hung sibling tool when this leaf's own descendant finished early.
    4. Conversely, a downstream root peer whose own unmodeled trailing tool extends to agent_end
       still suppresses the delegating root's trailing gap.
    """
    cfg = LengthPenaltyConfig(model=ModelPricingConfig(output_tokens_per_second=100.0))

    # 1. Root p0 [0, 1] spawns subagent c0 [1.5, 5.0] (which ends on a blocking bash tool) AND
    #    runs a hung sibling bash tool until agent_end=50.0.
    b1 = _TraceBuilder(agent_start=0.0, agent_end=50.0)
    u1 = b1.add_user(None, "p0")
    p0 = b1.add_turn(
        u1,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[
            ToolCall(id="sp1", name="spawn_agent", arguments="{}"),
            ToolCall(id="hung1", name="bash", arguments='{"cmd":"sleep 999"}'),
        ],
    )
    c1_u = b1.add_user(None, "c0")
    b1.add_turn(
        c1_u,
        input_tokens=100,
        output_tokens=100,
        start=1.5,
        end=5.0,
        tool_calls=[ToolCall(id="cb1", name="bash", arguments='{"cmd":"echo hi"}')],
        links=[(p0, "subagent_call")],
    )
    # p0(1.0) + hung sibling bash(49.0) = 50.0s.
    assert evaluate_budget(extract_execution_graph(b1.build()), cfg).time == pytest.approx(50.0)

    # 2. Root p0 [0, 1] launches bg2 AND runs a hung sibling bash tool; concurrent peer c0 [0.5, 3]
    #    terminally awaits bg2 with job_duration_s=2.0 (finishing at t=3.0, long before agent_end=50.0).
    b2 = _TraceBuilder(agent_start=0.0, agent_end=50.0)
    u2 = b2.add_user(None, "launcher")
    b2.add_turn(
        u2,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[
            ToolCall(id="tc_launch2", name="start_bg", arguments="{}"),
            ToolCall(id="hung2", name="bash", arguments='{"cmd":"sleep 999"}'),
        ],
    )
    uc2 = b2.add_user(None, "awaiter")
    b2.add_turn(
        uc2,
        input_tokens=100,
        output_tokens=100,
        start=0.5,
        end=3.0,
        tool_calls=[ToolCall(id="tc_wait2", name="wait_bg", arguments="{}")],
    )
    t2 = b2.build()
    t2.info[TOOL_EVENTS_INFO_KEY] = [
        {"tool_call_id": "tc_launch2", "kind": "start_bg", "job_id": "bg2"},
        {"tool_call_id": "tc_wait2", "kind": "wait_bg", "awaits_job_id": "bg2", "job_duration_s": 2.0},
    ]
    # p0(1.0) + max(bg2(2.0), hung sibling bash(49.0)) = 50.0s.
    assert evaluate_budget(extract_execution_graph(t2), cfg).time == pytest.approx(50.0)

    # 3. Root p0 [0, 1] spawns c0 [1.5, 5.0] AND runs a hung sibling bash tool; an unrelated
    #    concurrent root agent x0 [0.5, 50.0] ends at agent_end=50.0.
    b3 = _TraceBuilder(agent_start=0.0, agent_end=50.0)
    u3 = b3.add_user(None, "p0")
    p3 = b3.add_turn(
        u3,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[
            ToolCall(id="sp3", name="spawn_agent", arguments="{}"),
            ToolCall(id="hung3", name="bash", arguments='{"cmd":"sleep 999"}'),
        ],
    )
    ux = b3.add_user(None, "unrelated-root")
    b3.add_turn(ux, input_tokens=100, output_tokens=100, start=0.5, end=50.0)
    c3_u = b3.add_user(None, "c0")
    b3.add_turn(c3_u, input_tokens=100, output_tokens=100, start=1.5, end=5.0, links=[(p3, "subagent_call")])
    # x0 is not a descendant of p0, so p0(1.0) + hung sibling bash(49.0) = 50.0s.
    assert evaluate_budget(extract_execution_graph(b3.build()), cfg).time == pytest.approx(50.0)

    # 4. Root p0 [0, 1] hands off to root peer b0 [2, 48] whose own unmodeled trailing tool runs
    #    to agent_end=50.0 -> p0 suppresses its trailing gap and b0 bills [48, 50] = 2.0s.
    b4 = _TraceBuilder(agent_start=0.0, agent_end=50.0)
    u4 = b4.add_user(None, "p0")
    p4 = b4.add_turn(
        u4,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[ToolCall(id="h4", name="handoff", arguments="{}")],
    )
    ub4 = b4.add_user(None, "b0")
    b4.add_turn(
        ub4,
        input_tokens=100,
        output_tokens=100,
        start=2.0,
        end=48.0,
        tool_calls=[ToolCall(id="peer_bash", name="bash", arguments='{"cmd":"sleep 2"}')],
        links=[(p4, "handoff")],
    )
    # p0(1.0) + 0 + b0(1.0) + peer_bash(2.0) = 4.0s (NOT p0(1.0) + 49.0 = 50.0s).
    assert evaluate_budget(extract_execution_graph(b4.build()), cfg).time == pytest.approx(4.0)


def test_model_overhead_cost_and_parallel_tool_batching():
    """`model.overhead_cost` adds a fixed per-call cost across all turns (including off-critical-path
    subagents and `model_overrides`), rewarding parallel tool batching even when `lambda_time == 0`."""
    # 1 batched turn with 4 tool calls vs 4 sequential turns with 1 tool call each (same total tokens).
    b_par = _TraceBuilder()
    u_par = b_par.add_user(None, "parallel")
    c_par = b_par.add_turn(
        u_par,
        input_tokens=1000,
        output_tokens=400,
        start=0.0,
        end=4.0,
        tool_calls=[ToolCall(id=f"p{i}", name="read_file", arguments="{}") for i in range(4)],
    )
    b_par.add_tool_result(c_par, "p0", "read_file")

    b_seq = _TraceBuilder()
    prev = b_seq.add_user(None, "sequential")
    for i in range(4):
        prev = b_seq.add_turn(
            prev,
            input_tokens=1000,
            output_tokens=100,
            start=float(i * 2),
            end=float(i * 2 + 1),
            tool_calls=[ToolCall(id=f"s{i}", name="read_file", arguments="{}")],
        )
        prev = b_seq.add_tool_result(prev, f"s{i}", "read_file")

    cfg = LengthPenaltyConfig(
        lambda_cost=1.0,
        lambda_time=0.0,
        model=ModelPricingConfig(
            input_cost_per_million=0.0,
            cached_input_cost_per_million=0.0,
            output_cost_per_million=0.0,
            overhead_cost=0.02,
        ),
    )
    par_budget = evaluate_budget(extract_execution_graph(b_par.build()), cfg)
    seq_budget = evaluate_budget(extract_execution_graph(b_seq.build()), cfg)
    assert par_budget.model_cost == pytest.approx(0.02)
    assert seq_budget.model_cost == pytest.approx(0.08)

    # Off-critical-path parallel subagent turns still incur additive `overhead_cost` via `model_overrides`,
    # while `overhead_seconds` stays critical-path only.
    b_sub = _TraceBuilder()
    u_sub = b_sub.add_user(None, "root")
    p0 = b_sub.add_turn(u_sub, input_tokens=100, output_tokens=100, start=0.0, end=1.0, model="main")
    s_u = b_sub.add_user(None, "sub")
    s0 = b_sub.add_turn(
        s_u, input_tokens=100, output_tokens=100, start=1.5, end=2.0, model="fast", links=[(p0, "subagent_call")]
    )
    s1 = b_sub.add_turn(s0, input_tokens=200, output_tokens=100, start=2.2, end=2.8, model="fast")
    p1 = b_sub.add_turn(p0, input_tokens=200, output_tokens=500, start=1.5, end=10.0, model="main")
    b_sub.add_turn(
        p1, input_tokens=700, output_tokens=100, start=10.5, end=11.5, model="main", links=[(s1, "subagent_return")]
    )

    cfg_sub = LengthPenaltyConfig(
        lambda_cost=1.0,
        lambda_time=1.0,
        model=ModelPricingConfig(
            input_cost_per_million=0.0,
            output_cost_per_million=0.0,
            overhead_cost=0.05,
            overhead_seconds=1.0,
            output_tokens_per_second=100.0,
        ),
        model_overrides={
            "fast": ModelPricingConfig(
                input_cost_per_million=0.0,
                output_cost_per_million=0.0,
                overhead_cost=0.01,
                overhead_seconds=0.1,
                output_tokens_per_second=1000.0,
            )
        },
        tools=ToolPricingConfig(default_latency_seconds=0.0),
    )
    sub_budget = evaluate_budget(extract_execution_graph(b_sub.build()), cfg_sub)
    # Additive across all 5 calls: 3 main * 0.05 + 2 off-critical-path fast subagent * 0.01 = 0.17
    assert sub_budget.model_cost == pytest.approx(0.17)
    # Critical path: p0(1.0 + 1.0) -> p1(1.0 + 5.0) -> p2(1.0 + 1.0) = 10.0s (subagent 0.4s is off critical path)
    assert sub_budget.time == pytest.approx(10.0)

    with pytest.raises(ValueError):
        ModelPricingConfig(overhead_cost=-0.01)


def test_checkpoint_restore_upload_tail_and_scoring_stage_fallback():
    """1. Restored checkpoint without `held` never keeps an async upload `time.end` past `resume`.
    2. Latest restored checkpoint falls back to `timing.scoring.start` when `agent.start == 0.0`."""
    # 1. Checkpoint taken at t=3.0, restored at resume=103.0, async upload finishes later at t=115.0.
    #    Turn 2 starts at 105.0 (2s active gap after resume) and turn 3 starts at 112.0 (6s active gap).
    b = _TraceBuilder(agent_start=103.0, agent_end=120.0)
    c0 = b.add_turn(b.add_user(None), input_tokens=100, output_tokens=10, start=1.0, end=2.0)
    c1 = b.add_turn(c0, input_tokens=130, output_tokens=20, start=105.0, end=106.0)
    b.add_turn(c1, input_tokens=170, output_tokens=30, start=112.0, end=113.0)
    b.checkpoints.append(
        Checkpoint(id="r0", snapshots={}, node=c0, time=TimeSpan(start=3.0, end=115.0), held=0.0, restored=True)
    )
    g = extract_execution_graph(b.build())
    # Freeze is [3.0, 103.0] (NOT [3.0, 115.0]): gap0 = (105-2)-100 = 3s, gap1 = (112-106)-0 = 6s.
    assert g.edges[0].actual_gap_s == pytest.approx(3.0)
    assert g.edges[1].actual_gap_s == pytest.approx(6.0)

    # 2. Scoring-stage restore leaves agent.start == 0.0 with no following checkpoint, while
    #    timing.scoring.start marks the post-restore timestamp.
    b2 = _TraceBuilder(agent_start=0.0, agent_end=0.0)
    t0 = b2.add_turn(b2.add_user(None), input_tokens=100, output_tokens=10, start=1.0, end=2.0)
    b2.add_turn(t0, input_tokens=130, output_tokens=20, start=105.0, end=106.0)
    b2.checkpoints.append(
        Checkpoint(id="r_last", snapshots={}, node=t0, time=TimeSpan(start=3.0), agent_time=2.0, restored=True)
    )
    trace2 = b2.build()
    trace2.timing.scoring = TimeSpan(start=103.0, end=104.0)
    g2 = extract_execution_graph(trace2)
    assert g2.edges[0].actual_gap_s == pytest.approx(3.0)


def test_trailing_suppression_respects_configured_and_live_tool_latencies():
    """Root-leaf trailing-gap suppression evaluates against active `tools.latencies` in
    `evaluate_budget`, so live/configured overrides agree with billed latency on the same graph."""
    b = _TraceBuilder(agent_start=0.0, agent_end=50.0)
    u = b.add_user(None, "root")
    p0 = b.add_turn(
        u,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[
            ToolCall(id="sp", name="spawn_agent", arguments="{}"),
            ToolCall(id="hung", name="web_search", arguments="{}"),
        ],
    )
    cu = b.add_user(None, "child")
    b.add_turn(
        cu,
        input_tokens=100,
        output_tokens=100,
        start=1.5,
        end=10.0,
        tool_calls=[ToolCall(id="cb", name="bash", arguments="{}")],
        links=[(p0, "subagent_call")],
    )
    graph = extract_execution_graph(b.build())

    # Short configured latency on child's bash (2s < 40s gap to agent_end): child does NOT reach
    # agent_end, so root's unmodeled hung web_search keeps its 49s trailing gap.
    cfg_short = LengthPenaltyConfig(
        model=ModelPricingConfig(output_tokens_per_second=100.0),
        tools=ToolPricingConfig(latencies={"bash": 2.0}),
    )
    assert evaluate_budget(graph, cfg_short).time == pytest.approx(50.0)

    # Long configured latency on child's bash (40s >= 40s gap to agent_end): child DOES reach
    # agent_end, suppressing root's trailing gap -> p0(1.0) + spawn_gap(0.5) + c0(1.0) + bash(40.0) = 42.5s.
    cfg_long = LengthPenaltyConfig(
        model=ModelPricingConfig(output_tokens_per_second=100.0),
        tools=ToolPricingConfig(latencies={"bash": 40.0}),
    )
    assert evaluate_budget(graph, cfg_long).time == pytest.approx(42.5)


def test_terminal_await_with_late_launcher_does_not_suppress_ancestor_trailing_gap():
    """A terminal background-job await with a short duration whose unrelated launcher ended at
    `agent_end` must not mark the awaiter as reaching `agent_end` or suppress its ancestor's gap."""
    b = _TraceBuilder(agent_start=0.0, agent_end=50.0)
    u_root = b.add_user(None, "root")
    p0 = b.add_turn(
        u_root,
        input_tokens=100,
        output_tokens=100,
        start=0.0,
        end=1.0,
        tool_calls=[
            ToolCall(id="sp", name="spawn_agent", arguments="{}"),
            ToolCall(id="hung", name="bash", arguments='{"cmd":"sleep 999"}'),
        ],
    )
    u_launch = b.add_user(None, "unrelated-launcher")
    b.add_turn(
        u_launch,
        input_tokens=100,
        output_tokens=100,
        start=0.5,
        end=50.0,
        tool_calls=[ToolCall(id="tc_launch", name="start_bg", arguments="{}")],
    )
    u_wait = b.add_user(None, "early-awaiter")
    b.add_turn(
        u_wait,
        input_tokens=100,
        output_tokens=100,
        start=1.5,
        end=3.0,
        tool_calls=[ToolCall(id="tc_wait", name="wait_bg", arguments="{}")],
        links=[(p0, "subagent_call")],
    )
    trace = b.build()
    trace.info[TOOL_EVENTS_INFO_KEY] = [
        {"tool_call_id": "tc_launch", "kind": "start_bg", "job_id": "bg_late"},
        {"tool_call_id": "tc_wait", "kind": "wait_bg", "awaits_job_id": "bg_late", "job_duration_s": 2.0},
    ]
    cfg = LengthPenaltyConfig(model=ModelPricingConfig(output_tokens_per_second=100.0))
    # p0(1.0) + hung sibling bash(49.0) = 50.0s (not suppressed by early-awaiter).
    assert evaluate_budget(extract_execution_graph(trace), cfg).time == pytest.approx(50.0)
