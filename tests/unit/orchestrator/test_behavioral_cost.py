import asyncio

import numpy as np
import pytest
import verifiers.v1 as vf

from prime_rl.configs.blocks.algorithm import EchoAlgoConfig, GRPOAlgoConfig
from prime_rl.configs.blocks.behavioral_cost import BehavioralCostConfig, TurnCostDetectorConfig
from prime_rl.env.heads import EpisodeHead, episode_head
from prime_rl.orchestrator.algo.echo import EchoAlgorithm
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.credit import (
    SHAPED_REWARD_KEY,
    branch_token_advantages,
    token_advantages,
    trace_advantage,
    trace_rl_weight,
    trace_shaped_reward,
)
from prime_rl.orchestrator.train_sink import skip_reason


def _make_episode(
    reward: float,
    turns: list[tuple[vf.AssistantMessage, int]],
    *,
    node_costs: dict[int | str, float] | None = None,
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

    _append_chain(0, turns)
    if fork_from is not None:
        turn_idx, fork_turns = fork_from
        _append_chain(assistant_node_indices[turn_idx], fork_turns)

    info = {"node_costs": node_costs} if node_costs is not None else {}
    task = vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="solve task"))
    trace = vf.Trace(
        task=task,
        agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=True),
        nodes=nodes,
        rewards={"task": vf.Reward(score=reward)},
        info=info,
        is_completed=True,
        ok=True,
        stop_condition=stop_condition,
    )
    return vf.Episode(
        env=vf.EnvInfo(id="env", name="env"),
        task=task,
        traces=[trace],
        ok=True,
    )


def _score_group_sync(algo: GRPOAlgorithm, episodes: list[vf.Episode]) -> list[EpisodeHead]:
    async def _run() -> list[EpisodeHead]:
        for ep in episodes:
            await algo.score_episode(ep)
        heads = [episode_head(ep) for ep in episodes]
        await algo.score_group(heads)
        return heads

    return asyncio.run(_run())


def custom_node_scorer(trace: vf.Trace, *, cost: float = 0.2) -> dict[int, float]:
    return {
        idx: cost
        for idx, node in enumerate(trace.nodes)
        if node.sampled and isinstance(node.message, vf.AssistantMessage) and "BAD" in (node.message.content or "")
    }


def test_localized_vs_terminal_and_shaped_reward_provenance() -> None:
    # Node indices: 0=user, 1=assistant turn 0 (4 tokens), 2=tool, 3=assistant turn 1 (2 tokens).
    turns = [
        (vf.AssistantMessage(content="clean turn"), 4),
        (vf.AssistantMessage(content="violating turn"), 2),
    ]
    ep_pass_dirty = _make_episode(1.0, turns, node_costs={3: 0.4, 0: 9.0, 2: 9.0})
    ep_fail_clean = _make_episode(0.0, turns)

    algo_loc = GRPOAlgorithm(
        GRPOAlgoConfig(behavioral_cost=BehavioralCostConfig(mode="localized", max_cost=0.5)),
        clients=None,  # type: ignore[arg-type]
    )
    heads_loc = _score_group_sync(algo_loc, [ep_pass_dirty, ep_fail_clean])
    dirty_head, clean_head = heads_loc[0].traces[0], heads_loc[1].traces[0]

    # Non-trainable nodes (0, 2) are ignored; base_adv = 1.0 - 0.5 = +0.5.
    # Clean turn keeps +0.5; violating turn gets 0.5 - 0.4 = +0.1.
    tok_advs = token_advantages(dirty_head)
    assert tok_advs is not None
    np.testing.assert_allclose(tok_advs, [0.5, 0.5, 0.5, 0.5, 0.1, 0.1], atol=1e-6)
    # Must NOT stamp SHAPED_REWARD_KEY on localized per-token traces (credit.py contract).
    assert SHAPED_REWARD_KEY not in dirty_head.info
    assert trace_shaped_reward(dirty_head) is None
    # Uncharged peer still receives scalar reward advantage and shaped_reward provenance.
    assert trace_advantage(clean_head) == pytest.approx(-0.5)
    assert trace_shaped_reward(clean_head) == pytest.approx(0.0)

    # Terminal mode subtracts cost from reward before baseline and shifts both traces uniformly.
    ep_pass_dirty_t = _make_episode(1.0, turns, node_costs={3: 0.4})
    ep_fail_clean_t = _make_episode(0.0, turns)
    algo_term = GRPOAlgorithm(
        GRPOAlgoConfig(behavioral_cost=BehavioralCostConfig(mode="terminal", max_cost=0.5)),
        clients=None,  # type: ignore[arg-type]
    )
    heads_term = _score_group_sync(algo_term, [ep_pass_dirty_t, ep_fail_clean_t])
    # Shaped rewards: [0.6, 0.0], baseline: 0.3 -> advantages: [+0.3, -0.3].
    assert trace_advantage(heads_term[0].traces[0]) == pytest.approx(0.3)
    assert trace_shaped_reward(heads_term[0].traces[0]) == pytest.approx(0.6)
    assert trace_advantage(heads_term[1].traces[0]) == pytest.approx(-0.3)


def test_uniform_reward_group_admission_via_train_sink_and_echo() -> None:
    turns = [
        (vf.AssistantMessage(content="step 1"), 3),
        (vf.AssistantMessage(content="step 2"), 2),
    ]
    ep_a = _make_episode(1.0, turns, node_costs={3: 0.3})
    ep_b = _make_episode(1.0, turns)

    # Default apply_to_uniform_groups=False keeps GRPO skip_uniform_reward=True.
    algo_skip = GRPOAlgorithm(
        GRPOAlgoConfig(behavioral_cost=BehavioralCostConfig(mode="localized", apply_to_uniform_groups=False)),
        clients=None,  # type: ignore[arg-type]
    )
    assert algo_skip.skip_uniform_reward is True
    heads_skip = [episode_head(ep_a), episode_head(ep_b)]
    survivors_skip = [h.traces[0] for h in heads_skip]
    assert (
        skip_reason(
            survivors_skip,
            skip_uniform_reward=algo_skip.skip_uniform_reward,
            min_pass_rate=0.0,
            max_pass_rate=1.0,
            env_name="env",
        )
        == "uniform reward"
    )

    # With apply_to_uniform_groups=True, TrainSink admits the all-pass group and
    # charges ONLY the violating turn on ep_a while keeping clean turns and ep_b at 0.
    algo_admit = GRPOAlgorithm(
        GRPOAlgoConfig(behavioral_cost=BehavioralCostConfig(mode="localized", apply_to_uniform_groups=True)),
        clients=None,  # type: ignore[arg-type]
    )
    assert algo_admit.skip_uniform_reward is False
    heads_admit = _score_group_sync(algo_admit, [ep_a, ep_b])
    survivors_admit = [h.traces[0] for h in heads_admit]
    assert (
        skip_reason(
            survivors_admit,
            skip_uniform_reward=algo_admit.skip_uniform_reward,
            min_pass_rate=0.0,
            max_pass_rate=1.0,
            env_name="env",
        )
        is None
    )
    np.testing.assert_allclose(token_advantages(survivors_admit[0]), [0.0, 0.0, 0.0, -0.3, -0.3], atol=1e-6)
    assert trace_advantage(survivors_admit[1]) == pytest.approx(0.0)

    # All-fail uniform groups are NEVER charged even when apply_to_uniform_groups=True.
    ep_fail_a = _make_episode(0.0, turns, node_costs={3: 0.3})
    ep_fail_b = _make_episode(0.0, turns)
    heads_fail = _score_group_sync(algo_admit, [ep_fail_a, ep_fail_b])
    assert trace_advantage(heads_fail[0].traces[0]) == pytest.approx(0.0)

    # EchoAlgorithm respects apply_to_uniform_groups separately from charges_length.
    echo_admit = EchoAlgorithm(
        EchoAlgoConfig(behavioral_cost=BehavioralCostConfig(mode="localized", apply_to_uniform_groups=True)),
        clients=None,  # type: ignore[arg-type]
    )
    ep_e1 = _make_episode(1.0, turns, node_costs={3: 0.25})
    ep_e2 = _make_episode(1.0, turns)
    heads_echo = _score_group_sync(echo_admit, [ep_e1, ep_e2])
    np.testing.assert_allclose(token_advantages(heads_echo[0].traces[0]), [0.0, 0.0, 0.0, -0.25, -0.25], atol=1e-6)

    echo_default = EchoAlgorithm(
        EchoAlgoConfig(behavioral_cost=BehavioralCostConfig(mode="localized", apply_to_uniform_groups=False)),
        clients=None,  # type: ignore[arg-type]
    )
    ep_e3 = _make_episode(1.0, turns, node_costs={3: 0.25})
    ep_e4 = _make_episode(1.0, turns)
    heads_echo_default = _score_group_sync(echo_default, [ep_e3, ep_e4])
    assert trace_advantage(heads_echo_default[0].traces[0]) == pytest.approx(0.0)


def test_pluggable_detector_proportional_cap_fork_dedup_and_prompt_weight() -> None:
    turns = [
        (vf.AssistantMessage(content="BAD shared"), 2),
        (vf.AssistantMessage(content="BAD main"), 2),
    ]
    fork = (0, [(vf.AssistantMessage(content="clean fork"), 3)])
    ep_fork = _make_episode(1.0, turns, fork_from=fork)
    ep_fail = _make_episode(0.0, [(vf.AssistantMessage(content="ok"), 2)])

    algo = GRPOAlgorithm(
        GRPOAlgoConfig(
            loss_aggregation="prompt",
            behavioral_cost=BehavioralCostConfig(
                mode="localized",
                max_cost=0.3,
                detector=TurnCostDetectorConfig(
                    import_path=f"{__name__}.custom_node_scorer",
                    kwargs={"cost": 0.3},
                ),
            ),
        ),
        clients=None,  # type: ignore[arg-type]
    )
    heads = _score_group_sync(algo, [ep_fork, ep_fail])
    fork_head = heads[0].traces[0]
    # Shared BAD node (index 1) is counted once on branch 0; total raw = 0.6, capped to 0.3 -> 0.15 each.
    branch_advs = branch_token_advantages(fork_head)
    assert branch_advs is not None
    np.testing.assert_allclose(branch_advs[0], [0.35, 0.35, 0.35, 0.35], atol=1e-6)
    np.testing.assert_allclose(branch_advs[1], [0.5, 0.5, 0.5], atol=1e-6)
    # Prompt aggregation weight sums across all trainable tokens (4 + 3 + 2 = 9).
    assert trace_rl_weight(fork_head) == pytest.approx(1.0 / 9.0)


def test_invalid_node_costs_raise_value_error() -> None:
    ep = _make_episode(1.0, [(vf.AssistantMessage(content="hi"), 2)], node_costs={1: -0.1})
    algo = GRPOAlgorithm(
        GRPOAlgoConfig(behavioral_cost=BehavioralCostConfig(mode="localized")),
        clients=None,  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="finite and >= 0"):
        _score_group_sync(algo, [ep])
