import asyncio

import numpy as np
import pytest
import verifiers.v1 as vf
from pydantic import ValidationError

from prime_rl.configs.blocks.algorithm import EchoAlgoConfig, GRPOAlgoConfig
from prime_rl.configs.blocks.behavioral_cost import BehavioralCostConfig, TurnCostDetectorConfig
from prime_rl.configs.blocks.length_penalty import CostLengthPenaltyConfig
from prime_rl.env.heads import EpisodeHead, episode_head
from prime_rl.orchestrator.algo.echo import EchoAlgorithm
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.credit import (
    branch_token_advantages,
    token_advantages,
    trace_advantage,
    trace_rl_weight,
    trace_shaped_reward,
)


def _make_episode(
    reward: float,
    turns: list[tuple[vf.AssistantMessage, int]],
    *,
    response_rewrites: list[vf.InterceptRecord] | None = None,
    request_rewrites: list[vf.InterceptRecord] | None = None,
    stop_condition: str | None = None,
    fork_from: tuple[int, list[tuple[vf.AssistantMessage, int]]] | None = None,
) -> vf.Episode:
    """Build a finalized episode from ``(assistant_message, num_tokens)`` turns."""
    nodes: list[vf.MessageNode] = []
    next_token = 0

    def _take(n: int) -> list[int]:
        nonlocal next_token
        ids = list(range(next_token, next_token + n))
        next_token += n
        return ids

    prompt_ids = _take(2)
    nodes.append(
        vf.MessageNode(
            message=vf.UserMessage(content="solve task"),
            token_ids=prompt_ids,
            mask=[False] * len(prompt_ids),
            logprobs=[0.0] * len(prompt_ids),
            sampled=False,
            parent=None,
        )
    )
    parent = 0
    assistant_node_indices: list[int] = []

    def _append_chain(start_parent: int, chain: list[tuple[vf.AssistantMessage, int]]) -> int:
        cur = start_parent
        for idx, (msg, n_tokens) in enumerate(chain):
            ids = _take(n_tokens)
            nodes.append(
                vf.MessageNode(
                    message=msg,
                    token_ids=ids,
                    mask=[True] * n_tokens,
                    logprobs=[-0.1] * n_tokens,
                    sampled=True,
                    parent=cur,
                )
            )
            cur = len(nodes) - 1
            assistant_node_indices.append(cur)
            if idx < len(chain) - 1:
                obs_ids = _take(1)
                nodes.append(
                    vf.MessageNode(
                        message=vf.ToolMessage(content="ok", tool_call_id=f"c{idx}"),
                        token_ids=obs_ids,
                        mask=[False],
                        logprobs=[0.0],
                        sampled=False,
                        parent=cur,
                    )
                )
                cur = len(nodes) - 1
        return cur

    last_node = _append_chain(parent, turns)
    if fork_from is not None:
        turn_idx, fork_turns = fork_from
        _append_chain(assistant_node_indices[turn_idx], fork_turns)

    total_output = sum(n for _, n in turns) + (sum(n for _, n in fork_from[1]) if fork_from else 0)
    trace = vf.Trace[vf.TaskData](
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=nodes,
        calls=[vf.ModelCall(node=last_node, usage=vf.Usage(prompt_tokens=2, completion_tokens=total_output))],
        rewards={"reward": vf.Reward(score=reward)},
        response_rewrites=response_rewrites or [],
        request_rewrites=request_rewrites or [],
        stop_condition=stop_condition,
        passed=reward >= 0.5,
        ok=True,
        is_completed=True,
    )
    return vf.Episode(
        env=vf.EnvInfo(id="test", name="test"),
        task=trace.task,
        group=vf.GroupInfo(id="g0", index=0),
        traces=[trace],
        ok=True,
    )


def _run_pipeline(algo: GRPOAlgorithm, episodes: list[vf.Episode]) -> list[EpisodeHead]:
    async def _run() -> list[EpisodeHead]:
        heads: list[EpisodeHead] = []
        for episode in episodes:
            await algo.finalize_episode(episode)
            # Round-trip through JSON to verify TraceHead wire fidelity.
            raw = episode_head(episode).model_dump(mode="json")
            heads.append(EpisodeHead.model_validate(raw))
        await algo.score_group(heads)
        return heads

    return asyncio.run(_run())


def _custom_detector_flag_last(trace: vf.Trace, penalty: float = 0.25) -> dict[int, float]:
    sampled = [i for i, node in enumerate(trace.nodes) if node.sampled]
    return {sampled[-1]: penalty} if sampled else {}


def _custom_detector_negative(trace: vf.Trace) -> dict[int, float]:
    return {1: -0.1}


def test_behavioral_cost_config_validation(tmp_path):
    from pydantic_config import cli

    with pytest.raises(ValidationError):
        BehavioralCostConfig(long_turn_cost=0.1)
    cfg = BehavioralCostConfig(long_turn_tokens=100, long_turn_cost=0.1)
    assert cfg.mode == "localized"

    toml_file = tmp_path / "grpo_behavioral.toml"
    toml_file.write_text(
        "[behavioral_cost]\n"
        'mode = "localized_mass_matched"\n'
        'apply_to = "passed"\n'
        "malformed_tool_call_cost = 0.25\n"
        "empty_turn_cost = 0.1\n"
        "max_cost = 0.5\n"
        "max_mass_scale = 6.0\n"
    )
    parsed = cli(GRPOAlgoConfig, args=["@", str(toml_file)])
    assert parsed.behavioral_cost is not None
    assert parsed.behavioral_cost.mode == "localized_mass_matched"
    assert parsed.behavioral_cost.apply_to == "passed"
    assert parsed.behavioral_cost.malformed_tool_call_cost == 0.25
    assert parsed.behavioral_cost.max_mass_scale == 6.0


def test_localized_vs_terminal_preserves_clean_turns():
    malformed_turn = vf.AssistantMessage(tool_calls=[vf.ToolCall(id="c1", name="bash", arguments="{not valid json")])
    clean_turn = vf.AssistantMessage(tool_calls=[vf.ToolCall(id="c2", name="bash", arguments='{"cmd": "pytest"}')])
    final_turn = vf.AssistantMessage(content="fixed")

    # Passing rollout has 1 malformed turn (4 tokens) flanked by clean turns (10, 6 tokens).
    # Failing rollout is completely clean.
    def _episodes() -> list[vf.Episode]:
        return [
            _make_episode(1.0, [(clean_turn, 10), (malformed_turn, 4), (final_turn, 6)]),
            _make_episode(0.0, [(clean_turn, 10), (final_turn, 10)]),
        ]

    # Mode A: localized — clean turns keep pure GRPO advantage (+0.5); only violating turn pays -0.3.
    loc_algo = GRPOAlgorithm(
        GRPOAlgoConfig(
            behavioral_cost=BehavioralCostConfig(mode="localized", malformed_tool_call_cost=0.3, max_cost=0.5)
        ),
        clients=None,
    )
    loc_heads = _run_pipeline(loc_algo, _episodes())
    pass_trace, fail_trace = loc_heads[0].traces[0], loc_heads[1].traces[0]

    assert token_advantages(fail_trace) is None
    assert trace_advantage(fail_trace) == pytest.approx(-0.5, abs=1e-6)
    assert trace_shaped_reward(pass_trace) == pytest.approx(1.0, abs=1e-6)

    per_tok = token_advantages(pass_trace)
    assert per_tok is not None
    expected = np.array([0.5] * 10 + [0.2] * 4 + [0.5] * 6, dtype=np.float32)
    np.testing.assert_allclose(per_tok, expected, atol=1e-6)
    assert pass_trace.metrics["behavioral_cost/malformed_tool_calls"] == 1.0
    assert pass_trace.metrics["behavioral_cost/violation_turns"] == 1.0
    assert pass_trace.metrics["behavioral_cost/clean_turn_advantage"] == pytest.approx(0.5, abs=1e-6)
    assert pass_trace.metrics["behavioral_cost/violation_turn_advantage"] == pytest.approx(0.2, abs=1e-6)

    # Mode B: terminal — whole passing rollout shifts down before baseline.
    term_algo = GRPOAlgorithm(
        GRPOAlgoConfig(
            behavioral_cost=BehavioralCostConfig(mode="terminal", malformed_tool_call_cost=0.3, max_cost=0.5)
        ),
        clients=None,
    )
    term_heads = _run_pipeline(term_algo, _episodes())
    t_pass, t_fail = term_heads[0].traces[0], term_heads[1].traces[0]

    assert token_advantages(t_pass) is None
    # shaped rewards = [0.7, 0.0], baseline = 0.35 -> advantages = [+0.35, -0.35]
    assert trace_shaped_reward(t_pass) == pytest.approx(0.7, abs=1e-6)
    assert trace_advantage(t_pass) == pytest.approx(0.35, abs=1e-6)
    assert trace_advantage(t_fail) == pytest.approx(-0.35, abs=1e-6)
    assert t_pass.metrics["behavioral_cost/clean_turn_advantage"] == pytest.approx(0.35, abs=1e-6)
    assert t_pass.metrics["behavioral_cost/violation_turn_advantage"] == pytest.approx(0.35, abs=1e-6)


def test_localized_mass_matched_and_cap():
    empty_turn = vf.AssistantMessage(content="   ")
    clean_turn = vf.AssistantMessage(content="working")

    # Total tokens L=20, violating turn has 4 tokens -> exact ratio L/L_viol = 5.0.
    episodes = [
        _make_episode(1.0, [(clean_turn, 10), (empty_turn, 4), (clean_turn, 6)]),
        _make_episode(0.0, [(clean_turn, 20)]),
    ]
    algo = GRPOAlgorithm(
        GRPOAlgoConfig(
            behavioral_cost=BehavioralCostConfig(
                mode="localized_mass_matched",
                empty_turn_cost=0.2,
                max_mass_scale=8.0,
            )
        ),
        clients=None,
    )
    heads = _run_pipeline(algo, episodes)
    pass_trace = heads[0].traces[0]
    per_tok = token_advantages(pass_trace)
    assert per_tok is not None
    # Negative mass = 0.2 * 5.0 * 4 = 4.0 == terminal mass 0.2 * 20 = 4.0.
    expected = np.array([0.5] * 10 + [0.5 - 1.0] * 4 + [0.5] * 6, dtype=np.float32)
    np.testing.assert_allclose(per_tok, expected, atol=1e-6)
    assert pass_trace.metrics["behavioral_cost/mass_scale"] == pytest.approx(5.0, abs=1e-6)

    # Very short violating turn (1 token out of 50) hits max_mass_scale cap (8.0).
    short_episodes = [
        _make_episode(1.0, [(clean_turn, 49), (empty_turn, 1)]),
        _make_episode(0.0, [(clean_turn, 50)]),
    ]
    short_heads = _run_pipeline(algo, short_episodes)
    short_trace = short_heads[0].traces[0]
    assert short_trace.metrics["behavioral_cost/mass_scale"] == pytest.approx(8.0, abs=1e-6)
    short_advs = token_advantages(short_trace)
    assert short_advs is not None
    assert short_advs[-1] == pytest.approx(0.5 - 0.2 * 8.0, abs=1e-6)


def test_builtin_detectors_repeated_leaked_intercept_and_long_turn():
    call_a = vf.AssistantMessage(tool_calls=[vf.ToolCall(id="1", name="search", arguments='{"q": "foo", "k": 1}')])
    # Semantically identical JSON (different key order) immediately following call_a -> repeated!
    call_a_repeat = vf.AssistantMessage(
        tool_calls=[vf.ToolCall(id="2", name="search", arguments='{"k": 1, "q": "foo"}')]
    )
    call_b = vf.AssistantMessage(tool_calls=[vf.ToolCall(id="3", name="edit", arguments='{"path": "a.py"}')])
    # Same as call_a, but NOT consecutive (call_b intervened) -> must NOT be flagged!
    call_a_later = vf.AssistantMessage(
        tool_calls=[vf.ToolCall(id="4", name="search", arguments='{"q": "foo", "k": 1}')]
    )
    leaked_tag = vf.AssistantMessage(content='Let me run <tool_call>{"name":"bash"}</tool_call>')

    ep = _make_episode(
        1.0,
        [(call_a, 5), (call_a_repeat, 5), (call_b, 12), (call_a_later, 5), (leaked_tag, 5)],
        # Assistant node indices: prompt=0, turn0=1, obs=2, turn1=3, obs=4, turn2=5, obs=6, turn3=7, obs=8, turn4=9
        response_rewrites=[
            vf.InterceptRecord(handler="format_guard", node=7),
            vf.InterceptRecord(handler="ignored_hook", node=1),
        ],
    )
    other = _make_episode(0.0, [(vf.AssistantMessage(content="fail"), 10)])

    algo = GRPOAlgorithm(
        GRPOAlgoConfig(
            behavioral_cost=BehavioralCostConfig(
                mode="localized",
                max_cost=None,
                malformed_tool_call_cost=0.15,
                repeated_tool_call_cost=0.1,
                intercept_cost=0.2,
                intercept_handlers=["format_guard"],
                long_turn_tokens=10,
                long_turn_cost=0.05,
            )
        ),
        clients=None,
    )
    heads = _run_pipeline(algo, [ep, other])
    trace = heads[0].traces[0]
    assert trace.turn_costs == {0: [0.0, 0.1, 0.05, 0.2, 0.15]}
    assert trace.metrics["behavioral_cost/repeated_tool_calls"] == 1.0
    assert trace.metrics["behavioral_cost/long_turns"] == 1.0
    assert trace.metrics["behavioral_cost/intercepts"] == 1.0
    assert trace.metrics["behavioral_cost/malformed_tool_calls"] == 1.0


def test_max_cost_scales_proportionally_and_preserves_multibranch_clean_siblings():
    empty = vf.AssistantMessage(content="")
    clean = vf.AssistantMessage(content="clean")
    # Branch 0: turn0 (clean, 4), turn1 (empty, 4), turn2 (empty, 4) -> raw costs [0, 0.4, 0.4]
    # Branch 1 forks from turn0: turn0 shared (not retrained), fork_turn (clean, 6) -> costs [0.0]
    ep = _make_episode(
        1.0,
        [(clean, 4), (empty, 4), (empty, 4)],
        fork_from=(0, [(clean, 6)]),
    )
    other = _make_episode(0.0, [(clean, 8)])

    algo = GRPOAlgorithm(
        GRPOAlgoConfig(behavioral_cost=BehavioralCostConfig(mode="localized", empty_turn_cost=0.4, max_cost=0.4)),
        clients=None,
    )
    heads = _run_pipeline(algo, [ep, other])
    trace = heads[0].traces[0]
    by_branch = branch_token_advantages(trace)
    assert by_branch is not None
    # Total raw cost 0.8 capped to 0.4 -> each violating turn gets 0.2.
    np.testing.assert_allclose(by_branch[0], np.array([0.5] * 4 + [0.3] * 4 + [0.3] * 4, dtype=np.float32), atol=1e-6)
    # Clean sibling branch MUST retain base advantage +0.5 (never silently zeroed).
    np.testing.assert_allclose(by_branch[1], np.array([0.5] * 6, dtype=np.float32), atol=1e-6)


def test_apply_to_passed_skip_stop_condition_and_composition():
    empty = vf.AssistantMessage(content="")
    clean = vf.AssistantMessage(content="ok")

    episodes = [
        _make_episode(1.0, [(clean, 5), (empty, 5)], stop_condition="max_turn_tokens"),
        _make_episode(1.0, [(clean, 5), (empty, 5)]),
        _make_episode(0.0, [(clean, 5), (empty, 5)]),
    ]
    algo = GRPOAlgorithm(
        GRPOAlgoConfig(
            length_penalty=CostLengthPenaltyConfig(weight=0.01),
            loss_aggregation="prompt",
            behavioral_cost=BehavioralCostConfig(
                mode="localized",
                apply_to="passed",
                empty_turn_cost=0.25,
                skip_stop_conditions=["max_turn_tokens"],
            ),
        ),
        clients=None,
    )
    heads = _run_pipeline(algo, episodes)
    exempt_pass, charged_pass, failed = heads[0].traces[0], heads[1].traces[0], heads[2].traces[0]

    # Trace 0 exempt by stop_condition, Trace 2 exempt by apply_to="passed" -> both scalar.
    assert token_advantages(exempt_pass) is None
    assert token_advantages(failed) is None
    assert exempt_pass.metrics["behavioral_cost/applied_total"] == 0.0
    assert failed.metrics["behavioral_cost/applied_total"] == 0.0

    # Trace 1 charged on turn 1 only, AND prompt-level rl_weight applied to all traces.
    assert token_advantages(charged_pass) is not None
    assert charged_pass.metrics["behavioral_cost/applied_total"] == pytest.approx(0.25, abs=1e-6)
    expected_rl_weight = 1.0 / 30.0
    for head in heads:
        assert trace_rl_weight(head.traces[0]) == pytest.approx(expected_rl_weight, abs=1e-6)


def test_custom_detector_and_echo_inheritance():
    clean = vf.AssistantMessage(content="ok")
    episodes = [
        _make_episode(1.0, [(clean, 4), (clean, 4)]),
        _make_episode(0.0, [(clean, 8)]),
    ]
    algo = EchoAlgorithm(
        EchoAlgoConfig(
            behavioral_cost=BehavioralCostConfig(
                mode="localized",
                detector=TurnCostDetectorConfig(
                    import_path=f"{__name__}._custom_detector_flag_last",
                    kwargs={"penalty": 0.2},
                ),
            )
        ),
        clients=None,
    )
    heads = _run_pipeline(algo, episodes)
    pass_trace = heads[0].traces[0]
    per_tok = token_advantages(pass_trace)
    assert per_tok is not None
    np.testing.assert_allclose(per_tok, np.array([0.5] * 4 + [0.3] * 4, dtype=np.float32), atol=1e-6)
    assert pass_trace.metrics["behavioral_cost/detector_turns"] == 1.0

    bad_algo = GRPOAlgorithm(
        GRPOAlgoConfig(
            behavioral_cost=BehavioralCostConfig(
                detector=TurnCostDetectorConfig(import_path=f"{__name__}._custom_detector_negative")
            )
        ),
        clients=None,
    )
    with pytest.raises(ValueError, match="invalid cost"):
        _run_pipeline(bad_algo, [_make_episode(1.0, [(clean, 4)])])
