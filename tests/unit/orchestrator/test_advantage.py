import asyncio

import numpy as np
import pytest
import verifiers.v1 as vf

from prime_rl.configs.blocks.algorithm import (
    DebugAlgoConfig,
    EchoAlgoConfig,
    GRPOAlgoConfig,
    HierarchicalGRPOAlgoConfig,
    MaxRLAlgoConfig,
    RAEAlgoConfig,
)
from prime_rl.configs.blocks.length_penalty import LengthPenaltyConfig, ModelPricingConfig
from prime_rl.env.heads import EpisodeHead, episode_head
from prime_rl.orchestrator.algo import DebugAlgorithm, HierarchicalGRPOAlgorithm, RAEAlgorithm
from prime_rl.orchestrator.algo.budget import evaluate_budget, extract_execution_graph
from prime_rl.orchestrator.algo.echo import EchoAlgorithm
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.algo.max_rl import MaxRLAlgorithm
from prime_rl.orchestrator.algo.routing import assign_advantage
from prime_rl.orchestrator.credit import trace_advantage, trace_shaped_reward
from tests.unit.orchestrator.test_train_sink import received, train_trace


def _build_episode(
    reward: float,
    *,
    sampled_lengths: list[int],
    obs_lengths: list[int] | None = None,
    env_name: str = "test",
    metrics: dict | None = None,
) -> vf.Episode:
    """Build a training trace as an alternating message graph.

    ``sampled_lengths`` gives the token count of each model turn (a sampled
    ``AssistantMessage`` node); ``obs_lengths`` (one shorter, if given) gives the
    token count of the non-sampled observation node injected *after* each turn
    (tool output / user feedback).
    """
    obs_lengths = obs_lengths or []
    nodes: list[vf.MessageNode] = []
    parent: int | None = None
    next_token = 0

    def _take(n: int) -> list[int]:
        nonlocal next_token
        ids = list(range(next_token, next_token + n))
        next_token += n
        return ids

    # Leading user prompt (never trainable).
    prompt_ids = _take(1)
    nodes.append(
        vf.MessageNode(
            message=vf.UserMessage(content="q"),
            token_ids=prompt_ids,
            mask=[False] * len(prompt_ids),
            logprobs=[0.0] * len(prompt_ids),
            sampled=False,
            parent=parent,
        )
    )
    parent = len(nodes) - 1

    # Trace token counts are usage-based, so carry provider usage on the final turn's call:
    # every model-generated token as completion, the leading prompt + tool observations as the
    # fed-in context (num_input_tokens = num_total_tokens - num_output_tokens).
    output_tokens = sum(sampled_lengths)
    input_tokens = 1 + sum(obs_lengths)
    calls: list[vf.ModelCall] = []

    for i, n_sampled in enumerate(sampled_lengths):
        ids = _take(n_sampled)
        is_last = i == len(sampled_lengths) - 1
        nodes.append(
            vf.MessageNode(
                message=vf.AssistantMessage(content="a"),
                token_ids=ids,
                mask=[True] * n_sampled,
                logprobs=[-0.1] * n_sampled,
                sampled=True,
                parent=parent,
            )
        )
        parent = len(nodes) - 1
        if is_last:
            calls.append(
                vf.ModelCall(
                    node=parent,
                    usage=vf.Usage(prompt_tokens=input_tokens, completion_tokens=output_tokens),
                )
            )
        if i < len(obs_lengths):
            obs_ids = _take(obs_lengths[i])
            nodes.append(
                vf.MessageNode(
                    message=vf.ToolMessage(content="t", tool_call_id="x"),
                    token_ids=obs_ids,
                    mask=[False] * obs_lengths[i],
                    logprobs=[0.0] * obs_lengths[i],
                    sampled=False,
                    parent=parent,
                )
            )
            parent = len(nodes) - 1

    trace = vf.Trace[vf.TaskData](
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=nodes,
        calls=calls,
        rewards={"reward": vf.Reward(score=reward)},
        metrics=metrics or {},
        passed=reward >= 0.5,
        ok=True,
    )
    episode = vf.Episode(
        env=vf.EnvInfo(id=env_name, name=env_name),
        task=trace.task,
        group=vf.GroupInfo(id="group"),
        traces=[trace],
        ok=True,
    )
    return episode


def _make_episode(
    reward: float,
    completion_len: int = 1,
    num_turns: int = 1,
    env_name: str = "test",
    metrics: dict | None = None,
) -> vf.Episode:
    """Build a training trace carrying ``completion_len`` model-sampled tokens split
    across ``num_turns`` sampled turns. Always carries at least one trainable
    token so credit broadcasts somewhere."""
    num_turns = max(num_turns, 1)
    per_turn, rem = divmod(max(completion_len, 1), num_turns)
    sampled_lengths = [per_turn + (rem if i == 0 else 0) for i in range(num_turns)]
    sampled_lengths = [max(n, 1) for n in sampled_lengths]
    return _build_episode(reward, sampled_lengths=sampled_lengths, env_name=env_name, metrics=metrics)


def _make_group(rewards, completion_lengths=None, num_turns=None) -> list[vf.Episode]:
    """Build one group of training traces from 1D arrays of rewards/lengths/turns —
    exactly what ``score_group`` sees."""
    episodes = []
    for i, reward in enumerate(rewards):
        cl = int(completion_lengths[i]) if completion_lengths is not None else 1
        nt = int(num_turns[i]) if num_turns is not None else 1
        episodes.append(_make_episode(float(reward), cl, nt))
    return episodes


def _scalar(episode: vf.Episode) -> float:
    """The per-rollout advantage an algorithm assigned."""
    advantage = trace_advantage(episode.traces[0])
    assert advantage is not None, "episode has no trainable token"
    return advantage


def _score(algo, group: list[vf.Episode]) -> list[EpisodeHead]:
    """Drive ``algo.score_group`` over the group's heads."""
    heads = [episode_head(episode) for episode in group]
    asyncio.run(algo.score_group(heads))
    return heads


def _grpo_heads(group: list[vf.Episode], length_penalty=None, length_weighted_baseline=False) -> list[EpisodeHead]:
    config = GRPOAlgoConfig(length_penalty=length_penalty, length_weighted_baseline=length_weighted_baseline)
    return _score(GRPOAlgorithm(config, clients=None), group)


def _grpo(group: list[vf.Episode], length_penalty=None, length_weighted_baseline=False) -> list[float]:
    """Drive ``GRPOAlgorithm.score_group`` over the group's heads and read back each per-rollout scalar."""
    return [_scalar(head) for head in _grpo_heads(group, length_penalty, length_weighted_baseline)]


def _max_rl(group: list[vf.Episode]) -> list[float]:
    """Drive ``MaxRLAlgorithm.score_group`` over the group's heads and read back each per-rollout scalar."""
    return [_scalar(head) for head in _score(MaxRLAlgorithm(MaxRLAlgoConfig(), clients=None), group)]


def _shaped(heads: list[EpisodeHead]) -> list[float | None]:
    """The shaped reward recorded on each rollout's trace."""
    return [trace_shaped_reward(head.traces[0]) for head in heads]


# --------------------------------------------------------------------------
# GRPO / MaxRL: group-relative credit, assigned in score_group.
# --------------------------------------------------------------------------


def test_grpo_plain_mean():
    advs = _grpo(_make_group(rewards=[1.0, 0.5, 0.8], completion_lengths=[10, 12, 8]))
    assert len(advs) == 3
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)


def test_grpo_singleton_group_is_zero():
    # A group of size 1 has reward == mean, so its advantage is 0.
    assert _grpo([_build_episode(0.7, sampled_lengths=[2])]) == pytest.approx([0.0], abs=1e-6)


def test_grpo_length_weighted_baseline():
    # L = [10 + 20 (two turns, observation excluded), 10]: b = (30 * 1 + 10 * 0) / 40 = 0.75
    group = [
        _build_episode(1.0, sampled_lengths=[10, 20], obs_lengths=[5]),
        _build_episode(0.0, sampled_lengths=[10]),
    ]
    advs = _grpo(group, length_weighted_baseline=True)
    assert advs == pytest.approx([0.25, -0.75])
    # per-token advantage is zero-mean across the group's trainable tokens
    assert 30 * advs[0] + 10 * advs[1] == pytest.approx(0.0, abs=1e-6)
    # with a length penalty, the weighted baseline applies to the shaped rewards:
    # outputs = [30, 10], penalty = 0.01 * output = [0.3, 0.1], shaped = [0.7, -0.1]
    # b = (30 * 0.7 + 10 * (-0.1)) / 40 = 20 / 40 = 0.5
    cfg = LengthPenaltyConfig(
        lambda_cost=1.0,
        model=ModelPricingConfig(input_cost_per_million=0.0, output_cost_per_million=10_000.0),
    )
    group = [
        _build_episode(1.0, sampled_lengths=[10, 20], obs_lengths=[5]),
        _build_episode(0.0, sampled_lengths=[10]),
    ]
    advs = _grpo(group, length_penalty=cfg, length_weighted_baseline=True)
    assert advs == pytest.approx([0.7 - 0.5, -0.1 - 0.5])


def _budget_shaped(group: list[vf.Episode], cfg: LengthPenaltyConfig) -> list[float]:
    shaped = []
    for episode in group:
        trace = episode.traces[0]
        budget = evaluate_budget(extract_execution_graph(trace), cfg)
        penalty = cfg.lambda_cost * budget.cost + cfg.lambda_time * budget.time
        if cfg.max_penalty is not None:
            penalty = min(penalty, cfg.max_penalty)
        shaped.append(trace.reward - penalty)
    return shaped


def test_budget_penalty_charges_each_rollout_its_own_cost():
    def group():
        return [_make_episode(1.0, 10), _make_episode(1.0, 40), _make_episode(0.0, 10), _make_episode(0.0, 40)]

    cfg = LengthPenaltyConfig(
        lambda_cost=1.0,
        model=ModelPricingConfig(output_cost_per_million=5_000.0, input_cost_per_million=1_250.0),
    )
    shaped = _budget_shaped(group(), cfg)
    # solved and failed rollouts pay the same for the same cost: no pass-rate scaling, no group normalization
    assert shaped[0] - shaped[1] == pytest.approx(shaped[2] - shaped[3]) and shaped[3] < shaped[2] < 0
    assert _grpo(group(), length_penalty=cfg) == pytest.approx([s - sum(shaped) / 4 for s in shaped], abs=1e-6)

    # a rollout's shaped reward does not depend on the rest of its group
    solo = [_make_episode(1.0, 10), _make_episode(0.0, 10)]
    assert _budget_shaped(solo, cfg)[0] == pytest.approx(shaped[0])

    # max_penalty clips large penalties when set
    clipped = LengthPenaltyConfig(
        lambda_cost=1e6,
        max_penalty=1.0,
        model=ModelPricingConfig(output_cost_per_million=1_000.0),
    )
    assert _grpo(group(), length_penalty=clipped) == pytest.approx([0.5, 0.5, -0.5, -0.5], abs=1e-6)

    # lambda_cost = lambda_time = 0 reduces to plain GRPO
    off = LengthPenaltyConfig(lambda_cost=0.0, lambda_time=0.0)
    assert _grpo(group(), length_penalty=off) == pytest.approx(_grpo(group()), abs=1e-6)

    # a group where every rollout failed is not charged
    all_failed = [_make_episode(0.0, 10), _make_episode(0.0, 40)]
    assert _grpo(all_failed, length_penalty=cfg) == pytest.approx([0.0, 0.0])


@pytest.mark.parametrize(
    "stop,skip_stop_conditions,exempt",
    [
        ("max_turn_tokens", None, True),
        ("max_turns", None, False),
        ("bad_format", ["bad_format"], True),
        ("max_turn_tokens", [], False),
    ],
)
def test_budget_penalty_skips_listed_stop_conditions(stop, skip_stop_conditions, exempt):
    group = [_make_episode(1.0, 40), _make_episode(-1.0, 40)]
    group[1].traces[0].stop(stop)
    kwargs = dict(
        lambda_cost=1.0,
        model=ModelPricingConfig(output_cost_per_million=5_000.0, input_cost_per_million=5_000.0),
    )
    if skip_stop_conditions is not None:
        kwargs["skip_stop_conditions"] = skip_stop_conditions
    cfg = LengthPenaltyConfig(**kwargs)
    shaped = _budget_shaped(group, cfg)
    if exempt:
        shaped[1] = -1.0
    expected = [s - sum(shaped) / 2 for s in shaped]
    heads = _grpo_heads(group, length_penalty=cfg)
    assert [_scalar(head) for head in heads] == pytest.approx(expected, abs=1e-6)
    assert _shaped(heads) == pytest.approx(shaped)


def test_max_rl_mean_normalized():
    # mean 0.25: the success gets (1 - 0.25)/0.25 = 3, failures (0 - 0.25)/0.25 = -1
    assert _max_rl(_make_group(rewards=[1.0, 0.0, 0.0, 0.0])) == pytest.approx([3.0, -1.0, -1.0, -1.0])
    # no-success groups carry no signal (the paper's K=0 convention) ...
    assert _max_rl(_make_group(rewards=[0.0, 0.0])) == pytest.approx([0.0, 0.0])
    # ... and all-success groups center to zero like GRPO
    assert _max_rl(_make_group(rewards=[1.0, 1.0])) == pytest.approx([0.0, 0.0])


def test_grpo_prompt_loss_aggregation_weights_sum_to_one_per_group():
    """Each group's rl weights total 1, spread as 1/T_q over its trainable tokens, whatever its length."""
    algo = GRPOAlgorithm(GRPOAlgoConfig(loss_aggregation="prompt"), clients=None)
    for lengths in ([10, 30], [100, 300]):
        group = [received(episode) for episode in _make_group(rewards=[1.0, 0.0], completion_lengths=lengths)]
        asyncio.run(algo.score_group(group))
        weights = [w for episode in group for sample in train_trace(episode.traces[0]) for w in sample.rl_weights]
        assert sorted(set(weights)) == pytest.approx([0.0, 1.0 / sum(lengths)])
        assert sum(weights) == pytest.approx(1.0)


def test_grpo_reconfigure_applies_new_length_penalty():
    """A live update swaps the penalty for groups scored afterwards."""
    cfg = LengthPenaltyConfig(
        lambda_cost=1.0,
        model=ModelPricingConfig(output_cost_per_million=10_000.0),
    )
    algo = GRPOAlgorithm(GRPOAlgoConfig(), clients=None)
    algo.reconfigure(GRPOAlgoConfig(length_penalty=cfg))
    group = [episode_head(episode) for episode in _make_group(rewards=[1.0, 1.0, 0.0], completion_lengths=[10, 20, 30])]

    asyncio.run(algo.score_group(group))

    assert [_scalar(episode) for episode in group] == pytest.approx(
        _grpo(_make_group(rewards=[1.0, 1.0, 0.0], completion_lengths=[10, 20, 30]), length_penalty=cfg)
    )


# --------------------------------------------------------------------------
# Shaped reward: the reward each advantage derives from, recorded with it.
# --------------------------------------------------------------------------

OUTPUT_ONLY = LengthPenaltyConfig(
    lambda_cost=1.0,
    model=ModelPricingConfig(input_cost_per_million=0.0, output_cost_per_million=10_000.0),
)


@pytest.mark.parametrize(
    "length_penalty,rewards,expected",
    [
        (None, [1.0, 0.0], [1.0, 0.0]),
        # 0.01 * output_tokens on [10, 40] -> penalties [0.1, 0.4]
        (OUTPUT_ONLY, [1.0, 0.0], [0.9, -0.4]),
        # groups where no rollout passed and no reward is above 0 are not charged
        (OUTPUT_ONLY, [0.0, 0.0], [0.0, 0.0]),
        (OUTPUT_ONLY, [-0.2, -0.1], [-0.2, -0.1]),
        # partial credit where no rollout passed is still charged
        (OUTPUT_ONLY, [0.3, 0.4], [0.2, 0.0]),
        # groups where every rollout passed are charged in full
        (OUTPUT_ONLY, [1.0, 1.0], [0.9, 0.6]),
        (OUTPUT_ONLY, [1.0, 0.8], [0.9, 0.4]),
    ],
)
def test_grpo_shaped_reward(length_penalty, rewards, expected):
    heads = _grpo_heads(_make_group(rewards, completion_lengths=[10, 40]), length_penalty=length_penalty)
    assert _shaped(heads) == pytest.approx(expected)


def test_default_length_penalty_emulates_legacy_cost():
    """Setting only lambda_cost with default LengthPenaltyConfig emulates legacy CostLengthPenaltyConfig:
    1:0:1 (new_input, cached_input, output) per 1M tokens, max_penalty=1.0 clip, skipping solved-all/none
    and skip_stop_conditions."""
    # Two-turn episode: turn 0 has 1 new prompt token + 10 output; turn 1 has 5 new obs tokens (cached=11) + 20 output
    # Total legacy cost tokens = (1 + 10) + (5 + 20) = 36 tokens.
    # Single-turn episode: 1 new prompt token + 10 output = 11 tokens.
    cfg = LengthPenaltyConfig(lambda_cost=10_000.0)  # equivalent to legacy weight = 0.01 per token
    group = [
        _build_episode(1.0, sampled_lengths=[10, 20], obs_lengths=[5]),
        _build_episode(0.0, sampled_lengths=[10]),
    ]
    heads = _grpo_heads(group, length_penalty=cfg)
    assert _shaped(heads) == pytest.approx([1.0 - 0.36, 0.0 - 0.11])

    # Default max_penalty=1.0 clips large penalties, while max_penalty=None leaves them unclipped.
    huge_cfg = LengthPenaltyConfig(lambda_cost=1_000_000.0)  # 1.0 per token -> raw penalties [36.0, 11.0]
    clipped_heads = _grpo_heads(
        [_build_episode(1.0, sampled_lengths=[10, 20], obs_lengths=[5]), _build_episode(0.0, sampled_lengths=[10])],
        length_penalty=huge_cfg,
    )
    assert _shaped(clipped_heads) == pytest.approx([0.0, -1.0])

    unclipped_heads = _grpo_heads(
        [_build_episode(1.0, sampled_lengths=[10, 20], obs_lengths=[5]), _build_episode(0.0, sampled_lengths=[10])],
        length_penalty=huge_cfg.model_copy(update={"max_penalty": None}),
    )
    assert _shaped(unclipped_heads) == pytest.approx([1.0 - 36.0, 0.0 - 11.0])


@pytest.mark.parametrize("length_weighted_baseline", [False, True])
@pytest.mark.parametrize(
    "length_penalty",
    [
        None,
        LengthPenaltyConfig(
            lambda_cost=1.0,
            lambda_time=0.01,
            model=ModelPricingConfig(
                output_cost_per_million=5_000.0,
                input_cost_per_million=1_250.0,
                overhead_seconds=0.5,
                output_tokens_per_second=100.0,
            ),
        ),
    ],
)
def test_grpo_advantage_is_shaped_reward_minus_baseline(length_penalty, length_weighted_baseline):
    """The logged shaped reward is the one trained on: every advantage is its shaped reward minus
    the group's (plain or token-weighted) mean shaped reward."""
    for rewards in ([1.0, 0.0, 0.5, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]):
        group = _make_group(rewards, completion_lengths=[10, 40, 25, 5], num_turns=[1, 3, 2, 1])
        traces = [head.traces[0] for head in _grpo_heads(group, length_penalty, length_weighted_baseline)]
        shaped = np.array([trace_shaped_reward(trace) for trace in traces])
        skipped = length_penalty is None or all(r <= 0.0 for r in rewards)
        if skipped:
            assert np.allclose(shaped, rewards)
        else:
            assert not np.allclose(shaped, rewards)
        weights = np.array([trace.trainable_tokens if length_weighted_baseline else 1 for trace in traces])
        baseline = (weights * shaped).sum() / weights.sum()
        assert [trace_advantage(trace) for trace in traces] == pytest.approx(shaped - baseline, abs=1e-6)


@pytest.mark.parametrize(
    "algo,shaped,advantages",
    [
        (GRPOAlgorithm(GRPOAlgoConfig(), clients=None), [1.0, 0.0], [0.5, -0.5]),
        (
            HierarchicalGRPOAlgorithm(HierarchicalGRPOAlgoConfig(episode_agents=["solver"]), clients=None),
            [1.0, 0.0],
            [0.5, -0.5],
        ),
        # baseline: the agent's reward EMA from 0, updated after each trace
        (RAEAlgorithm(RAEAlgoConfig(decay=0.9), clients=None), [1.0, 0.0], [1.0, -0.1]),
        # advantages that are not a reward minus a baseline record no shaped reward
        (MaxRLAlgorithm(MaxRLAlgoConfig(), clients=None), [None, None], [1.0, -1.0]),
        (DebugAlgorithm(DebugAlgoConfig(), clients=None), [None, None], [1.0, 1.0]),
    ],
)
def test_shaped_reward_by_algorithm(algo, shaped, advantages):
    """Without shaping the shaped reward is the raw reward; errored and dropped rollouts are not
    scored, so they get neither an advantage nor a shaped reward."""
    group = _make_group(rewards=[1.0, 0.0, 1.0, 0.0])
    group[2].traces[0].ok = False
    group[3].traces[0].drop("judge: outcome=task_defect")
    traces = [head.traces[0] for head in _score(algo, group)]
    assert [trace_shaped_reward(trace) for trace in traces] == [*shaped, None, None]
    assert [trace_advantage(trace) for trace in traces] == pytest.approx([*advantages, None, None])


# --------------------------------------------------------------------------
# assign_advantage: one value broadcast over the rollout's trainable tokens.
# --------------------------------------------------------------------------


def test_assign_advantage_broadcasts_scalar():
    """A scalar broadcasts uniformly over the rollout's trainable (mask-True) tokens."""
    [trace] = received(_build_episode(0.0, sampled_lengths=[2])).traces
    # one user prompt token (masked) + 2 sampled tokens (trainable)
    assign_advantage(trace, 0.7)
    assert train_trace(trace)[0].advantages == pytest.approx([0.0, 0.7, 0.7])


def test_assign_advantage_zeros_non_trainable():
    """Non-trainable (mask=False) positions stay 0.0 under scalar broadcast."""
    # prompt(1, masked) + sampled(1) + obs(1, masked): mask is [F, T, F]
    [trace] = received(_build_episode(0.0, sampled_lengths=[1], obs_lengths=[1])).traces
    assign_advantage(trace, 0.7)
    assert train_trace(trace)[0].advantages == pytest.approx([0.0, 0.7, 0.0])


@pytest.mark.parametrize("cfg", [OUTPUT_ONLY])
@pytest.mark.parametrize("rewards", [[1.0, 0.0], [1.2, 0.7], [0.7, 0.2]])
def test_length_penalty_without_a_verdict_counts_reward_at_least_one(cfg, rewards):
    """A group without a verdict is shaped as if each reward >= 1 passed, rather than raising."""
    unjudged = [_make_episode(reward, length) for reward, length in zip(rewards, [10, 40])]
    judged = [_make_episode(reward, length) for reward, length in zip(rewards, [10, 40])]
    for unjudged_episode, judged_episode, reward in zip(unjudged, judged, rewards):
        unjudged_episode.traces[0].passed = None
        judged_episode.traces[0].passed = reward >= 1.0
    assert _shaped(_grpo_heads(unjudged, length_penalty=cfg)) == pytest.approx(
        _shaped(_grpo_heads(judged, length_penalty=cfg))
    )


@pytest.mark.parametrize("length_penalty", [OUTPUT_ONLY])
def test_echo_gives_a_uniform_reward_group_no_length_credit(length_penalty):
    """ECHO admits uniform-reward groups for its ce term; their rl advantage stays 0 under a length penalty."""
    group = _make_group([1.0, 1.0], completion_lengths=[10, 40])
    echo = EchoAlgorithm(EchoAlgoConfig(length_penalty=length_penalty), clients=None)
    assert [_scalar(head) for head in _score(echo, group)] == [0.0, 0.0]
    # GRPO shapes the same group by length; the sink never admits it for GRPO.
    assert _grpo(_make_group([1.0, 1.0], completion_lengths=[10, 40]), length_penalty=length_penalty)[0] > 0.0
