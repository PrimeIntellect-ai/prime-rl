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
from prime_rl.configs.blocks.length_penalty import (
    BudgetLengthPenaltyConfig,
    CostLengthPenaltyConfig,
    LinearLengthPenaltyConfig,
    LinearSubagentLengthPenaltyConfig,
)
from prime_rl.env.heads import EpisodeHead, episode_head
from prime_rl.orchestrator.algo import DebugAlgorithm, HierarchicalGRPOAlgorithm, RAEAlgorithm
from prime_rl.orchestrator.algo.echo import EchoAlgorithm
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm, length_penalty_tokens
from prime_rl.orchestrator.algo.max_rl import MaxRLAlgorithm
from prime_rl.orchestrator.algo.routing import assign_advantage
from prime_rl.orchestrator.credit import trace_advantage, trace_shaped_reward
from prime_rl.utils.logger import get_logger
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


def _length_penalty_tokens(trace: vf.Trace, subagent_token_weight: float) -> tuple[float, float]:
    """The output and new input tokens GRPO's length penalty weighs."""
    output, input, subagent_output, subagent_input = length_penalty_tokens(trace)
    return output + subagent_token_weight * subagent_output, input + subagent_token_weight * subagent_input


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
    # penalty = mean(r) * 0.5 * L / max(L) = [0.25, 1/12], shaped = [0.75, -1/12], b = (30 * 0.75 - 10 / 12) / 40
    cfg = LinearLengthPenaltyConfig(num_output_tokens_weight=0.5, num_input_tokens_weight=0.0, num_turns_weight=0.0)
    group = [
        _build_episode(1.0, sampled_lengths=[10, 20], obs_lengths=[5]),
        _build_episode(0.0, sampled_lengths=[10]),
    ]
    advs = _grpo(group, length_penalty=cfg, length_weighted_baseline=True)
    assert advs == pytest.approx([0.75 - 65 / 120, -1 / 12 - 65 / 120])


def _cost_shaped(group: list[vf.Episode], weight: float, w_out: float, w_in: float) -> list[float]:
    """Each rollout's reward minus its own clipped cost: weight per weighted token."""
    shaped = []
    for episode in group:
        output, input, subagent_output, subagent_input = length_penalty_tokens(episode.traces[0])
        cost = w_out * (output + subagent_output) + w_in * (input + subagent_input)
        shaped.append(episode.traces[0].reward - min(1.0, weight * cost))
    return shaped


def test_cost_penalty_charges_each_rollout_its_own_cost():
    def group():
        return [_make_episode(1.0, 10), _make_episode(1.0, 40), _make_episode(0.0, 10), _make_episode(0.0, 40)]

    lengths = [length_penalty_tokens(episode.traces[0]) for episode in group()]
    assert lengths[0][0] < lengths[1][0] and lengths[0] == lengths[2] and lengths[1] == lengths[3]
    cfg = CostLengthPenaltyConfig(weight=5e-3, num_output_tokens_weight=1.0, num_input_tokens_weight=0.25)
    shaped = _cost_shaped(group(), 5e-3, 1.0, 0.25)
    # solved and failed rollouts pay the same for the same length: no pass-rate scaling, no correctness gating
    assert shaped[0] - shaped[1] == pytest.approx(shaped[2] - shaped[3]) and shaped[3] < shaped[2] < 0
    assert _grpo(group(), length_penalty=cfg) == pytest.approx([s - sum(shaped) / 4 for s in shaped], abs=1e-6)

    # a rollout's shaped reward does not depend on the rest of its group
    solo = [_make_episode(1.0, 10), _make_episode(0.0, 10)]
    shaped_solo = _cost_shaped(solo, 5e-3, 1.0, 0.25)
    assert shaped_solo[0] == pytest.approx(shaped[0])

    # the input weight only scales the input term
    no_input = CostLengthPenaltyConfig(weight=5e-3, num_input_tokens_weight=0.0)
    shaped_out = _cost_shaped(group(), 5e-3, 1.0, 0.0)
    assert _grpo(group(), length_penalty=no_input) == pytest.approx(
        [s - sum(shaped_out) / 4 for s in shaped_out], abs=1e-6
    )

    # the penalty is clipped at 1: past 1 / weight cost tokens, a success scores 0 and a failure -1
    huge = CostLengthPenaltyConfig(weight=1e3)
    assert _grpo(group(), length_penalty=huge) == pytest.approx([0.5, 0.5, -0.5, -0.5], abs=1e-6)
    # weight 0 is plain GRPO
    off = CostLengthPenaltyConfig(weight=0.0)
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
def test_cost_penalty_skips_listed_stop_conditions(stop, skip_stop_conditions, exempt):
    group = [_make_episode(1.0, 40), _make_episode(-1.0, 40)]
    group[1].traces[0].stop(stop)
    cfg = CostLengthPenaltyConfig(weight=5e-3)
    if skip_stop_conditions is not None:
        cfg = CostLengthPenaltyConfig(weight=5e-3, skip_stop_conditions=skip_stop_conditions)
    shaped = _cost_shaped(group, 5e-3, 1.0, 1.0)
    if exempt:
        shaped[1] = -1.0
    expected = [s - sum(shaped) / 2 for s in shaped]
    heads = _grpo_heads(group, length_penalty=cfg)
    assert [_scalar(head) for head in heads] == pytest.approx(expected, abs=1e-6)
    assert _shaped(heads) == pytest.approx(shaped)


def test_budget_penalty_charges_budget_share_and_rule_breaks():
    def group():
        return [
            _make_episode(1.0, 99),
            _make_episode(1.0, 399, metrics={"breaks": 3.0}),
            _make_episode(0.0, 99, metrics={"breaks": 30.0}),
            _make_episode(0.0, 399),
        ]

    tokens = [episode.traces[0].num_total_tokens for episode in group()]
    budget = 1000

    def centered(shaped):
        return [s - sum(shaped) / len(shaped) for s in shaped]

    length = [0.5 * (t / budget) ** 1.5 for t in tokens]
    cfg = BudgetLengthPenaltyConfig(budget=budget, alpha=1.5, weight=0.5)
    # every rollout of a group with a success pays its own share of the budget: a long failure ranks below a short one
    shaped = [r - min(1.0, c) for r, c in zip([1.0, 1.0, 0.0, 0.0], length)]
    assert _grpo(group(), length_penalty=cfg) == pytest.approx(centered(shaped), abs=1e-6)

    # charges: gamma per break and per turn of >= 300 tokens, capped together, inside the same clip
    charged = BudgetLengthPenaltyConfig(
        budget=budget,
        alpha=1.5,
        weight=0.5,
        penalty_metrics=["breaks"],
        penalty_weight=0.04,
        long_turn_tokens=300,
        long_turn_weight=0.1,
        max_charge=0.4,
    )
    charges = [0.0, 0.04 * 3 + 0.1, 0.4, 0.1]
    shaped = [r - min(1.0, c + q) for r, c, q in zip([1.0, 1.0, 0.0, 0.0], length, charges)]
    assert _grpo(group(), length_penalty=charged) == pytest.approx(centered(shaped), abs=1e-6)

    # apply_to = "solved": failures pay their charges, not their length
    solved = charged.model_copy(update={"apply_to": "solved"})
    shaped = [1.0 - length[0], 1.0 - length[1] - charges[1], -0.4, -0.1]
    assert _grpo(group(), length_penalty=solved) == pytest.approx(centered(shaped), abs=1e-6)

    # an ungraded rollout takes the fixed reward; a listed stop condition keeps its reward as is
    episodes = group()
    episodes[3].traces[0].info["scoring_skipped"] = "truncated"
    episodes[2].traces[0].stop("max_total_tokens")
    fixed = solved.model_copy(update={"ungraded_reward": -0.6, "skip_stop_conditions": ["max_total_tokens"]})
    shaped = [1.0 - length[0], 1.0 - length[1] - charges[1], 0.0, -0.6]
    assert _grpo(episodes, length_penalty=fixed) == pytest.approx(centered(shaped), abs=1e-6)

    # a group where every rollout failed is charged only with charge_failed_groups
    def failed():
        return [_make_episode(0.0, 99), _make_episode(0.0, 399, metrics={"breaks": 2.0})]

    assert _grpo(failed(), length_penalty=solved) == pytest.approx([0.0, 0.0], abs=1e-6)
    every_group = solved.model_copy(update={"charge_failed_groups": True})
    assert _grpo(failed(), length_penalty=every_group) == pytest.approx(centered([0.0, -0.08 - 0.1]), abs=1e-6)


def _failure_length_group(rewards=(1.0, 0.0, 0.0)):
    episodes = _make_group(rewards, completion_lengths=[9, 19, 59])
    for episode in episodes:
        episode.traces[0].stop("completed")
    return episodes


@pytest.mark.parametrize(
    "mode,failed_length",
    [("individual", [0.04, 0.36]), ("mean", [0.2, 0.2]), ("zero", [0.0, 0.0])],
)
@pytest.mark.parametrize("static_grade", [False, True])
def test_budget_failure_length_shapes_only_length(mode, failed_length, static_grade):
    episodes = _failure_length_group()
    if static_grade:
        for episode in episodes:
            trace = episode.traces[0]
            trace.rewards = {
                "solved": vf.Reward(score=0.0, weight=0.0),
                "static": vf.Reward(score=trace.reward, weight=1.0),
            }
    episodes[0].traces[0].metrics["breaks"] = 1.0
    episodes[1].traces[0].metrics["breaks"] = 2.0
    cfg = BudgetLengthPenaltyConfig(
        budget=100,
        alpha=2,
        failure_length=mode,
        penalty_metrics=["breaks"],
        penalty_weight=0.1,
        long_turn_tokens=50,
        long_turn_weight=0.05,
        max_charge=0.15,
    )
    heads = _grpo_heads(episodes, length_penalty=cfg)
    shaped = [0.89, -0.15 - failed_length[0], -0.05 - failed_length[1]]
    assert _shaped(heads) == pytest.approx(shaped)
    assert [_scalar(head) for head in heads] == pytest.approx([r - sum(shaped) / 3 for r in shaped])


@pytest.mark.parametrize("mode", ["mean", "zero"])
@pytest.mark.parametrize(
    "ineligible",
    [
        "all_failed",
        "all_solved",
        "one_failure",
        "nonbinary",
        "near_binary",
        "conflicting_verdict",
        "partial_group",
        "incomplete",
        "truncated",
        "exempt",
        "ungraded",
        "absent_reward",
        "null_reward",
        "null_auxiliary_grade",
        "nan_auxiliary_grade",
        "infinite_auxiliary_grade",
        "all_zero_weight",
        "non_unit_grade_weight",
        "nonfinite_grade_weight",
        "ambiguous_reward",
        "timeout",
        "trace_error",
        "episode_error",
        "dropped",
        "no_trainable_tokens",
        "multiple_traces",
        "individual_clip",
        "mean_clip",
        "negative_charge_metric",
        "infinite_charge_metric",
        "nan_charge_metric",
        "overflowed_charge",
    ],
)
def test_budget_failure_length_ineligible_groups_use_individual_costs(mode, ineligible):
    rewards = {
        "all_failed": (0.0, 0.0, 0.0),
        "all_solved": (1.0, 1.0, 1.0),
        "one_failure": (1.0, 0.0, 1.0),
        "nonbinary": (1.0, 0.0, 0.5),
        "near_binary": (1.0 - 1e-9, 0.0, 0.0),
    }.get(ineligible, (1.0, 0.0, 0.0))
    episodes = _failure_length_group(rewards)
    trace = episodes[1].traces[0]
    if ineligible == "incomplete":
        trace.is_completed = False
    elif ineligible == "conflicting_verdict":
        trace.passed = True
    elif ineligible == "truncated":
        trace.stop("max_total_tokens", override=True)
    elif ineligible == "exempt":
        trace.stop("exempt", override=True)
    elif ineligible == "ungraded":
        trace.info["scoring_skipped"] = "not graded"
    elif ineligible == "absent_reward":
        trace.rewards.clear()
    elif ineligible == "null_reward":
        trace.rewards["reward"] = None
    elif ineligible == "null_auxiliary_grade":
        trace.rewards["solved"] = None
    elif ineligible == "nan_auxiliary_grade":
        trace.rewards["solved"] = vf.Reward(score=float("nan"), weight=0.0)
    elif ineligible == "infinite_auxiliary_grade":
        trace.rewards["solved"] = vf.Reward(score=float("inf"), weight=0.0)
    elif ineligible == "all_zero_weight":
        trace.rewards["reward"].weight = 0.0
    elif ineligible == "non_unit_grade_weight":
        trace.rewards["reward"].weight = 0.5
    elif ineligible == "nonfinite_grade_weight":
        trace.rewards["reward"].weight = float("nan")
    elif ineligible == "ambiguous_reward":
        trace.rewards.update({"format": vf.Reward(score=1.0), "reward": vf.Reward(score=-1.0)})
    elif ineligible == "timeout":
        trace.is_timeout = True
    elif ineligible == "trace_error":
        trace.ok = False
    elif ineligible == "episode_error":
        episodes[1].ok = False
    elif ineligible == "dropped":
        trace.drop("filtered")
    elif ineligible == "multiple_traces":
        episodes[1].traces.append(_make_episode(0.0).traces[0])
        episodes[1].traces[-1].drop("filtered")
    elif ineligible == "individual_clip":
        episodes[2].traces[0].metrics["breaks"] = 0.5
    elif ineligible == "mean_clip":
        trace.metrics["breaks"] = 0.7
    elif ineligible == "negative_charge_metric":
        trace.metrics.update({"breaks": -0.05, "other_breaks": 0.15})
    elif ineligible == "infinite_charge_metric":
        episodes[0].traces[0].metrics["breaks"] = float("inf")
    elif ineligible == "nan_charge_metric":
        trace.metrics["breaks"] = float("nan")
    elif ineligible == "overflowed_charge":
        episodes[0].traces[0].metrics.update({"breaks": 1e308, "other_breaks": 1e308})

    def score(failure_length):
        cfg = BudgetLengthPenaltyConfig(
            budget=100,
            alpha=1,
            failure_length=failure_length,
            max_charge=0.8,
            penalty_metrics=["breaks", "other_breaks"],
            penalty_weight=1.0,
            skip_stop_conditions=["exempt"],
            ungraded_reward=-0.5,
        )
        heads = [episode_head(episode) for episode in episodes]
        if ineligible == "no_trainable_tokens":
            heads[1].traces[0].trainable_tokens = 0
        algo = GRPOAlgorithm(GRPOAlgoConfig(length_penalty=cfg), clients=None)
        asyncio.run(algo.score_group(heads, group_complete=ineligible != "partial_group"))
        return _shaped(heads), [trace_advantage(head.traces[0]) for head in heads]

    if ineligible in ("nan_auxiliary_grade", "infinite_auxiliary_grade", "nonfinite_grade_weight", "nan_charge_metric"):
        for variant in (mode, "individual"):
            with pytest.raises(ValueError, match="non-finite reward"):
                score(variant)
        return
    for observed, individual in zip(score(mode), score("individual"), strict=True):
        assert observed == pytest.approx(individual, rel=0, abs=0)


@pytest.mark.parametrize("mode", ["mean", "zero"])
def test_budget_failure_length_config_validation(mode):
    with pytest.raises(ValueError, match="apply_to"):
        BudgetLengthPenaltyConfig(budget=100, failure_length=mode, apply_to="solved")
    with pytest.raises(ValueError, match="charge_failed_groups"):
        BudgetLengthPenaltyConfig(budget=100, failure_length=mode, charge_failed_groups=True)
    with pytest.raises(ValueError, match="length_weighted_baseline"):
        GRPOAlgoConfig(
            length_penalty=BudgetLengthPenaltyConfig(budget=100, failure_length=mode),
            length_weighted_baseline=True,
        )


@pytest.mark.parametrize(
    "mode,effective_range,positive_failures",
    [("individual", (0.02, 0.9), 1), ("mean", (1.72 / 3, 1.72 / 3), 0), ("zero", (0.0, 0.0), 0)],
)
def test_budget_group_log_reports_original_and_effective_failure_costs(mode, effective_range, positive_failures):
    group = _make_group([1.0, 0.0, 0.0, 0.0], completion_lengths=[9, 1, 79, 89])
    for episode in group:
        episode.traces[0].stop("completed")
    cfg = BudgetLengthPenaltyConfig(budget=100, alpha=1, failure_length=mode, log_group_stats=True)
    messages = []
    logger = get_logger()
    sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")
    try:
        heads = _grpo_heads(group, length_penalty=cfg)
    finally:
        logger.remove(sink_id)

    metrics = [head.traces[0].metrics for head in heads]
    assert all(m["grpo_budget/eligible"] == 1 for m in metrics)
    assert "grpo_budget/positive_failure" not in metrics[0]
    assert sum(m["grpo_budget/positive_failure"] for m in metrics[1:]) == positive_failures
    deviation = sum(m["grpo_budget/failure_cost_deviation"] for m in metrics[1:])
    assert deviation > 0
    changed = sum(m["grpo_budget/failure_cost_change"] for m in metrics[1:])
    assert changed == pytest.approx({"individual": 0, "mean": deviation, "zero": 1.72}[mode])

    (message,) = [message for message in messages if message.startswith("grpo_budget_group ")]
    fields = dict(field.split("=") for field in message.split()[1:])
    assert fields["n"] == "4"
    assert fields["solved"] == "1"
    assert fields["failed"] == "3"
    assert fields["eligible"] == "1"
    assert fields["configured"] == fields["applied"] == mode
    assert float(fields["original_failure_length_min"]) == pytest.approx(0.02)
    assert float(fields["original_failure_length_max"]) == pytest.approx(0.9)
    assert (float(fields["failure_length_min"]), float(fields["failure_length_max"])) == pytest.approx(effective_range)
    assert int(fields["zero_grade_positive"]) == positive_failures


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


# --------------------------------------------------------------------------
# GRPO linear length penalty: pass_rate-scaled penalty before the baseline.
# --------------------------------------------------------------------------


def test_linear_equal_lengths_reduce_to_plain_grpo():
    """Equal completion length and turns → every rollout takes the same penalty
    fraction, so subtracting it leaves the centered advantages unchanged."""
    penalized = _grpo(
        _make_group(rewards=[1.0, 0.0, 1.0], completion_lengths=[10, 10, 10], num_turns=[2, 2, 2]),
        length_penalty=LinearLengthPenaltyConfig(),
    )
    plain = _grpo(_make_group(rewards=[1.0, 0.0, 1.0], completion_lengths=[10, 10, 10], num_turns=[2, 2, 2]))
    assert penalized == pytest.approx(plain, abs=1e-6)


def test_grpo_reconfigure_applies_new_length_penalty():
    """A live update swaps the penalty for groups scored afterwards."""
    cfg = LinearLengthPenaltyConfig(num_output_tokens_weight=0.25, num_input_tokens_weight=0.0, num_turns_weight=0.0)
    algo = GRPOAlgorithm(GRPOAlgoConfig(), clients=None)
    algo.reconfigure(GRPOAlgoConfig(length_penalty=cfg))
    group = [episode_head(episode) for episode in _make_group(rewards=[1.0, 1.0, 0.0], completion_lengths=[10, 20, 30])]

    asyncio.run(algo.score_group(group))

    assert [_scalar(episode) for episode in group] == pytest.approx(
        _grpo(_make_group(rewards=[1.0, 1.0, 0.0], completion_lengths=[10, 20, 30]), length_penalty=cfg)
    )


def test_linear_completion_term_penalizes_longer():
    """With only the completion term, longer completions get a larger penalty and a
    lower advantage; advantages stay zero-mean."""
    cfg = LinearLengthPenaltyConfig(num_output_tokens_weight=0.25, num_input_tokens_weight=0.0, num_turns_weight=0.0)
    advs = _grpo(_make_group(rewards=[0.5, 0.5, 0.5], completion_lengths=[10, 20, 30]), length_penalty=cfg)
    assert advs[0] > advs[1] > advs[2]
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)


def test_linear_context_term_penalizes_more_context():
    """The context term penalizes non-completion (prompt / tool-response) tokens: at
    equal completion length, more context tokens yields a lower advantage."""
    cfg = LinearLengthPenaltyConfig(num_output_tokens_weight=0.0, num_input_tokens_weight=0.25, num_turns_weight=0.0)
    group = [
        _build_episode(0.5, sampled_lengths=[10], obs_lengths=[]),
        _build_episode(0.5, sampled_lengths=[10], obs_lengths=[100]),
    ]
    advs = _grpo(group, length_penalty=cfg)
    assert advs[0] > advs[1]
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)


def test_linear_turns_term_penalizes_more_turns():
    """The turns term penalizes higher turn counts at equal token lengths."""
    cfg = LinearLengthPenaltyConfig(num_output_tokens_weight=0.0, num_input_tokens_weight=0.0, num_turns_weight=0.25)
    advs = _grpo(
        _make_group(rewards=[0.5, 0.5], completion_lengths=[100, 100], num_turns=[1, 4]),
        length_penalty=cfg,
    )
    assert advs[0] > advs[1]
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("subagent_token_weight", [0.0, 0.7, 1.0])
@pytest.mark.parametrize("term", ["num_output_tokens_weight", "num_input_tokens_weight", "num_turns_weight"])
def test_linear_subagent_tokens_follow_semantic_edges(subagent_token_weight, term):
    episode = _build_episode(0.5, sampled_lengths=[1])
    trace = episode.traces[0]
    trace.nodes.clear()
    trace.calls.clear()

    def turn(parent, input_tokens, output_tokens, links=()):
        prompt_id = len(trace.nodes)
        trace.nodes.append(vf.MessageNode(parent=parent, message=vf.UserMessage(content="q")))
        node_id = len(trace.nodes)
        trace.nodes.append(
            vf.MessageNode(
                parent=prompt_id,
                message=vf.AssistantMessage(content="a"),
                sampled=True,
                token_ids=[1] * output_tokens,
                mask=[True] * output_tokens,
                semantic_parents=[vf.ParentLink(node=source, type=kind) for source, kind in links],
            )
        )
        trace.calls.append(
            vf.ModelCall(
                node=node_id,
                usage=vf.Usage(prompt_tokens=input_tokens - 5, cached_input_tokens=5, completion_tokens=output_tokens),
            )
        )
        return node_id

    root = turn(None, 100, 10)
    child = turn(None, 115, 20, [(root, "subagent_call")])
    child_next = turn(child, 142, 30, [(child, "continuation")])
    summary = turn(None, 200, 40, [(child_next, "compaction_attempt")])
    resumed = turn(None, 60, 50, [(summary, "compaction")])
    nested = turn(None, 70, 60, [(resumed, "subagent_call")])
    root_next = turn(
        root,
        125,
        80,
        [(root, "continuation"), (resumed, "subagent_return"), (nested, "agent_message"), (child, "vendor:review")],
    )
    # A cancel closes a causal loop without changing which agent owns either turn.
    trace.nodes[child_next].semantic_parents.append(vf.ParentLink(node=root_next, type="subagent_cancel"))

    # Branches have separate physical roots; continued history is not recounted.
    expected_output = 90 + 200 * subagent_token_weight
    expected_input = 115 + 452 * subagent_token_weight
    assert _length_penalty_tokens(trace, subagent_token_weight) == pytest.approx((expected_output, expected_input))
    restored = vf.WireTrace.model_validate_json(trace.model_dump_json())
    assert _length_penalty_tokens(restored, subagent_token_weight) == pytest.approx((expected_output, expected_input))

    unlabelled = episode.model_copy(deep=True)
    for node in unlabelled.traces[0].nodes:
        node.semantic_parents.clear()
    assert _length_penalty_tokens(unlabelled.traces[0], subagent_token_weight) == pytest.approx((290, 567))

    cfg = LinearSubagentLengthPenaltyConfig(
        num_output_tokens_weight=0.0,
        num_input_tokens_weight=0.0,
        num_turns_weight=0.0,
        subagent_token_weight=subagent_token_weight,
    )
    setattr(cfg, term, 0.25)
    expected = {"num_output_tokens_weight": expected_output / 290, "num_input_tokens_weight": expected_input / 567}
    # both rollouts pass (pass rate 1): half the 0.25 penalty gap lands on each side of the baseline
    advantage = 0.125 * (1 - expected.get(term, 1.0))
    assert _grpo([episode, unlabelled], length_penalty=cfg) == pytest.approx([advantage, -advantage], abs=1e-6)
    assert trace.reward == 0.5
    assert trace.num_turns == 7
    assert sum(sum(node.mask) for node in trace.nodes) == 290

    # The plain linear penalty keeps its trace metrics and ignores semantic labels.
    linear = LinearLengthPenaltyConfig.model_validate(
        {k: v for k, v in cfg.model_dump().items() if k not in ("type", "subagent_token_weight")}
    )
    assert _grpo([episode, unlabelled], length_penalty=linear) == pytest.approx([0.0, 0.0], abs=1e-6)
    peer = _build_episode(0.5, sampled_lengths=[10])
    traces = [trace, peer.traces[0]]
    counts = {
        "num_output_tokens_weight": [t.num_output_tokens for t in traces],
        "num_input_tokens_weight": [t.num_total_tokens - t.num_output_tokens for t in traces],
        "num_turns_weight": [t.num_turns for t in traces],
    }[term]
    penalties = [0.25 * count / max(max(counts), 1) for count in counts]
    mean_penalty = sum(penalties) / len(penalties)
    assert _grpo([episode, peer], length_penalty=linear) == pytest.approx(
        [mean_penalty - penalty for penalty in penalties], abs=1e-6
    )


@pytest.mark.parametrize("penalty_type", [LinearLengthPenaltyConfig, LinearSubagentLengthPenaltyConfig])
@pytest.mark.parametrize("term", ["num_output_tokens_weight", "num_input_tokens_weight", "num_turns_weight"])
def test_length_penalty_ignores_discarded_compactions(penalty_type, term):
    episode = _build_episode(0.5, sampled_lengths=[5])
    trace = episode.traces[0]
    trace.calls[0].usage = vf.Usage(prompt_tokens=10, completion_tokens=5)
    trace.nodes.extend(
        [
            vf.MessageNode(parent=1, message=vf.UserMessage(content="summarize")),
            vf.MessageNode(
                parent=2,
                message=vf.AssistantMessage(content="discarded"),
                sampled=True,
                token_ids=[1],
                mask=[True],
                semantic_parents=[vf.ParentLink(node=1, type="compaction_attempt")],
            ),
            vf.MessageNode(
                parent=2,
                message=vf.AssistantMessage(content="summary"),
                sampled=True,
                token_ids=[2] * 10,
                mask=[True] * 10,
                semantic_parents=[vf.ParentLink(node=1, type="compaction_attempt")],
            ),
            vf.MessageNode(parent=None, message=vf.UserMessage(content="summary")),
            vf.MessageNode(
                parent=5,
                message=vf.AssistantMessage(content="answer"),
                sampled=True,
                token_ids=[3] * 15,
                mask=[True] * 15,
                semantic_parents=[vf.ParentLink(node=4, type="compaction")],
            ),
        ]
    )
    trace.calls.extend(
        [
            vf.ModelCall(node=3, usage=vf.Usage(prompt_tokens=1000, completion_tokens=1000)),
            vf.ModelCall(node=4, usage=vf.Usage(prompt_tokens=20, completion_tokens=10)),
            vf.ModelCall(node=6, usage=vf.Usage(prompt_tokens=30, completion_tokens=15)),
        ]
    )
    assert _length_penalty_tokens(trace, 1.0) == pytest.approx((30, 45))
    restored = vf.WireTrace.model_validate_json(trace.model_dump_json())
    assert _length_penalty_tokens(restored, 1.0) == pytest.approx((30, 45))

    # The same trained work and context, with no discarded generation.
    peer = episode.model_copy(deep=True)
    peer.traces[0].nodes[3].sampled = False
    peer.traces[0].nodes[3].mask = [False]
    peer.traces[0].calls[1].usage = vf.Usage(prompt_tokens=0, completion_tokens=0)
    kwargs = dict(num_output_tokens_weight=0.0, num_input_tokens_weight=0.0, num_turns_weight=0.0)
    kwargs[term] = 0.25
    penalty = penalty_type(**kwargs)
    assert _grpo([episode, peer], length_penalty=penalty) == pytest.approx([0.0, 0.0], abs=1e-6)


# --------------------------------------------------------------------------
# Shaped reward: the reward each advantage derives from, recorded with it.
# --------------------------------------------------------------------------

OUTPUT_ONLY = dict(num_output_tokens_weight=0.5, num_input_tokens_weight=0.0, num_turns_weight=0.0)


@pytest.mark.parametrize(
    "length_penalty,rewards,expected",
    [
        (None, [1.0, 0.0], [1.0, 0.0]),
        # pass_rate * 0.5 * output / max output, with outputs [10, 40]
        (LinearLengthPenaltyConfig(**OUTPUT_ONLY), [1.0, 0.0], [1.0 - 0.0625, -0.25]),
        (LinearSubagentLengthPenaltyConfig(**OUTPUT_ONLY), [1.0, 0.0], [1.0 - 0.0625, -0.25]),
        # weight * output, whatever the rest of the group
        (CostLengthPenaltyConfig(weight=1e-2, num_input_tokens_weight=0.0), [1.0, 0.0], [0.9, -0.4]),
        # groups where no rollout passed and no reward is above 0 are not charged
        (LinearLengthPenaltyConfig(**OUTPUT_ONLY), [0.0, 0.0], [0.0, 0.0]),
        (CostLengthPenaltyConfig(weight=1e-2), [0.0, 0.0], [0.0, 0.0]),
        (CostLengthPenaltyConfig(weight=1e-2), [-0.2, -0.1], [-0.2, -0.1]),
        # partial credit where no rollout passed is charged, as before Task.passed (the linear
        # scale, the pass rate, is 0 there)
        (CostLengthPenaltyConfig(weight=1e-2, num_input_tokens_weight=0.0), [0.3, 0.4], [0.2, 0.0]),
        (LinearLengthPenaltyConfig(**OUTPUT_ONLY), [0.3, 0.4], [0.3, 0.4]),
        # a group where every rollout passed is charged in full
        (LinearLengthPenaltyConfig(**OUTPUT_ONLY), [1.0, 0.8], [0.875, 0.3]),
        (LinearSubagentLengthPenaltyConfig(**OUTPUT_ONLY), [1.0, 0.8], [0.875, 0.3]),
        (CostLengthPenaltyConfig(weight=1e-2, num_input_tokens_weight=0.0), [1.0, 0.8], [0.9, 0.4]),
    ],
)
def test_grpo_shaped_reward(length_penalty, rewards, expected):
    heads = _grpo_heads(_make_group(rewards, completion_lengths=[10, 40]), length_penalty=length_penalty)
    assert _shaped(heads) == pytest.approx(expected)


@pytest.mark.parametrize("length_weighted_baseline", [False, True])
@pytest.mark.parametrize(
    "length_penalty",
    [
        None,
        LinearLengthPenaltyConfig(),
        LinearSubagentLengthPenaltyConfig(subagent_token_weight=0.5),
        CostLengthPenaltyConfig(weight=5e-3, num_input_tokens_weight=0.25),
    ],
)
def test_grpo_advantage_is_shaped_reward_minus_baseline(length_penalty, length_weighted_baseline):
    """The logged shaped reward is the one trained on: every advantage is its shaped reward minus
    the group's (plain or token-weighted) mean shaped reward."""
    for rewards in ([1.0, 0.0, 0.5, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]):
        group = _make_group(rewards, completion_lengths=[10, 40, 25, 5], num_turns=[1, 3, 2, 1])
        traces = [head.traces[0] for head in _grpo_heads(group, length_penalty, length_weighted_baseline)]
        shaped = np.array([trace_shaped_reward(trace) for trace in traces])
        skipped = length_penalty is None or all(r < 0.5 for r in rewards)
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


def test_linear_penalty_scales_with_pass_rate_not_mean_reward():
    # Signed rewards: the group mean is negative, but one rollout passed. Scaling the penalty by the
    # mean reward would pay the longer rollout a bonus; the pass rate (1/2) charges it.
    group = [_make_episode(-0.1, 10), _make_episode(-1.0, 40)]
    group[0].traces[0].passed = True
    cfg = LinearLengthPenaltyConfig(num_output_tokens_weight=0.5, num_input_tokens_weight=0.0, num_turns_weight=0.0)
    # penalty = 0.5 * 0.5 * L / max(L) = [0.0625, 0.25], shaped = [-0.1625, -1.25]
    assert _grpo(group, length_penalty=cfg) == pytest.approx([0.54375, -0.54375], abs=1e-6)


@pytest.mark.parametrize(
    "cfg",
    [
        LinearLengthPenaltyConfig(num_output_tokens_weight=0.5, num_input_tokens_weight=0.0, num_turns_weight=0.0),
        CostLengthPenaltyConfig(weight=1e-2, num_input_tokens_weight=0.0),
    ],
)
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


@pytest.mark.parametrize(
    "length_penalty",
    [
        LinearLengthPenaltyConfig(**OUTPUT_ONLY),
        CostLengthPenaltyConfig(weight=1e-2, num_input_tokens_weight=0.0),
    ],
)
def test_echo_gives_a_uniform_reward_group_no_length_credit(length_penalty):
    """ECHO admits uniform-reward groups for its ce term; their rl advantage stays 0 under a length penalty."""
    group = _make_group([1.0, 1.0], completion_lengths=[10, 40])
    echo = EchoAlgorithm(EchoAlgoConfig(length_penalty=length_penalty), clients=None)
    assert [_scalar(head) for head in _score(echo, group)] == [0.0, 0.0]
    # GRPO shapes the same group by length; the sink never admits it for GRPO.
    assert _grpo(_make_group([1.0, 1.0], completion_lengths=[10, 40]), length_penalty=length_penalty)[0] > 0.0
