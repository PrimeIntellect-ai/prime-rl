import math
from itertools import count
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf

from prime_rl.orchestrator.credit import SHAPED_REWARD_KEY
from prime_rl.orchestrator.metrics import (
    EvalAccumulator,
    EvalEpisodes,
    MetricWindow,
    RolloutWindow,
    Stat,
    TrainEpisodes,
)
from prime_rl.orchestrator.utils import compute_pass_metrics, group_passed

_ids = count()


def mk(
    reward: float = 0.0,
    *,
    passed: bool | None = None,
    episode_id: str = "",
    agent_name: str = "agent",
    num_total_tokens: int = 10,
    num_input_tokens: int = 4,
    num_output_tokens: int = 6,
    num_turns: int = 1,
    num_branches: int = 1,
    is_truncated: bool = False,
    is_timeout: bool = False,
    is_completed: bool = True,
    has_error: bool = False,
    error_type: str = "error",
    dropped: str | None = None,
    stop_condition: str | None = None,
    metrics: dict | None = None,
    rewards: dict | None = None,
    env_name: str = "env",
    group_id: str = "g0",
    trainable: bool = True,
    is_trainable: bool = True,
    is_admitted: bool = True,
    shaped_reward: float | None = None,
    setup: float = 0.0,
    agent: float = 0.0,
    agent_model: float = 0.0,
    agent_harness: float = 0.0,
    finalize: float = 0.0,
    scoring: float = 0.0,
):
    """Build one episode around a trace-shaped metrics fixture."""
    trace = SimpleNamespace(
        id=f"t{next(_ids)}",
        reward=reward,
        passed=passed,
        rewards=rewards or {},
        num_total_tokens=num_total_tokens,
        num_input_tokens=num_input_tokens,
        num_output_tokens=num_output_tokens,
        num_turns=num_turns,
        num_branches=num_branches,
        is_truncated=is_truncated,
        is_timeout=is_timeout,
        is_completed=is_completed,
        has_error=has_error,
        last_error=SimpleNamespace(type=error_type) if has_error else None,
        dropped=dropped,
        is_dropped=dropped is not None,
        stop_condition=stop_condition,
        metrics=metrics or {},
        agent=SimpleNamespace(trainable=trainable, name=agent_name),
        info={"advantage": 1.0 if is_trainable else 0.0}
        | ({SHAPED_REWARD_KEY: shaped_reward} if shaped_reward is not None else {}),
        nodes=[SimpleNamespace(advantages=None, sampler_support=None)],
        branch_advantages={},
        calls=[],
        timing=SimpleNamespace(
            setup=SimpleNamespace(duration=setup),
            agent=SimpleNamespace(
                duration=agent,
                model=SimpleNamespace(duration=agent_model),
                harness=SimpleNamespace(duration=agent_harness),
            ),
            finalize=SimpleNamespace(duration=finalize),
            scoring=SimpleNamespace(duration=scoring),
        ),
    )
    episode = SimpleNamespace(
        id=episode_id or f"e{next(_ids)}",
        traces=[trace],
        ok=not has_error,
        env=SimpleNamespace(id=env_name, name=env_name),
        group=SimpleNamespace(id=group_id),
    )
    episode._sampled_trace_ids = {trace.id}
    episode._admitted = is_admitted
    return episode


def combine(*episodes):
    """Combine trace fixtures into one multi-trace episode."""
    first = episodes[0]
    first.traces = [trace for episode in episodes for trace in episode.traces]
    first._sampled_trace_ids = {trace_id for episode in episodes for trace_id in episode._sampled_trace_ids}
    first._admitted = all(episode._admitted for episode in episodes)
    return first


def train_episodes(episodes) -> TrainEpisodes:
    sampled_trace_ids = {trace_id for episode in episodes for trace_id in episode._sampled_trace_ids}
    admitted = {episode.id for episode in episodes if episode._admitted}
    return TrainEpisodes(episodes, sampled_trace_ids, admitted)


def train_wandb(episodes, subset: str = "all") -> dict:
    return train_episodes(episodes).metrics.to_wandb(prefix="train/agg", subset=subset)


def test_stat():
    s = Stat([1.0, 2.0, 3.0])
    assert (s.mean(), s.max(), s.min()) == (2.0, 3.0, 1.0)
    assert (s.p10(), s.p90()) == pytest.approx((1.2, 2.8))  # linear-interpolated percentiles
    assert s.to_dict("p") == pytest.approx({"p/mean": 2.0, "p/max": 3.0, "p/min": 1.0, "p/p10": 1.2, "p/p90": 2.8})
    assert Stat([]).p90() == 0.0 and Stat([]).to_dict("p") == {}


def test_numeric_windows_preserve_distributions_and_rate_denominators():
    groups = [
        [mk(reward=1, group_id="a", stop_condition="length", is_truncated=True), mk(group_id="a")],
        [mk(group_id="b", stop_condition="done", has_error=True), mk(group_id="b", stop_condition="done")],
        [mk(group_id="c", agent_name="judge", trainable=False)],
    ]
    window = MetricWindow()
    for group in groups:
        window.extend(train_episodes(group).metrics.snapshot(prefix="train/agg", subset="all"))
    out = window.to_dict()
    assert out == pytest.approx(train_wandb([episode for group in groups for episode in group]))
    assert out["train/agg/all/agent/stop_condition/length"] == pytest.approx(1 / 3)
    assert out["train/agg/all/agent/stop_condition/generation_truncated"] == 1 / 4
    assert out["train/agg/all/agent/solved_none"] == 1 / 2
    assert out["train/agg/all/agent/reward/p90"] == pytest.approx(0.7)


def test_container_effective_by_env_and_listlike():
    rc = train_episodes(
        [
            mk(env_name="a"),
            mk(env_name="a", has_error=True),
            mk(env_name="b", is_admitted=False),
            mk(env_name="b"),
        ]
    )
    assert len(rc) == 4 and [episode.env.name for episode in rc] == ["a", "a", "b", "b"]
    eff = rc.effective
    assert isinstance(eff, TrainEpisodes) and len(eff) == 2
    assert all(not episode.traces[0].has_error and episode in rc.episodes for episode in eff)
    by_env = rc.by_env()
    assert set(by_env) == {"a", "b"} and len(by_env["a"]) == 2 and isinstance(by_env["a"], TrainEpisodes)
    added = mk()
    rc.append(added, sampled_trace_ids=added._sampled_trace_ids, admitted=added._admitted)
    assert len(rc) == 5


def test_to_wandb_distributions():
    m = train_episodes(
        [
            mk(reward=1.0, num_total_tokens=10, num_input_tokens=4),
            mk(reward=0.0, num_total_tokens=20, num_input_tokens=6),
        ]
    ).metrics
    assert m.num_input_tokens.mean() == 5.0  # fluent Stat access
    out = m.to_wandb(prefix="train/agg", subset="all")
    assert out["train/agg/all/agent/reward/mean"] == 0.5
    assert "train/agg/all/reward/mean" not in out  # trace-level metrics are agent-only
    assert out["train/agg/all/num_total_tokens/mean"] == 15.0
    assert out["train/agg/all/num_total_tokens/max"] == 20.0  # single-trace episodes: one value per rollout
    assert out["train/agg/all/num_input_tokens/mean"] == 5.0
    assert out["train/agg/all/num_output_tokens/mean"] == 6.0


def test_episode_and_agent_levels():
    # Two proposer-solver episodes: one proposer + two solvers each (the solver fan-out).
    episodes = [
        combine(
            mk(reward=1.0, num_turns=1, agent_name="proposer", episode_id="e1"),
            mk(reward=0.0, num_turns=2, agent_name="solver", episode_id="e1"),
            mk(reward=1.0, num_turns=4, agent_name="solver", episode_id="e1"),
        ),
        combine(
            mk(reward=0.0, num_turns=3, agent_name="proposer", episode_id="e2"),
            mk(reward=1.0, num_turns=6, agent_name="solver", episode_id="e2"),
            mk(reward=0.0, num_turns=8, agent_name="solver", episode_id="e2"),
        ),
    ]
    m = train_episodes(episodes).metrics
    assert m.num_turns.mean() == 12.0  # episode-level sums: 1+2+4 and 3+6+8
    assert m.num_total_tokens.values == [30.0, 30.0]  # summed across the episode's traces
    out = m.to_wandb(prefix="train/agg", subset="all")
    assert out["train/agg/all/num_turns/mean"] == 12.0
    assert out["train/agg/all/proposer/num_turns/mean"] == 2.0  # (1 + 3) / 2
    assert out["train/agg/all/solver/num_turns/mean"] == 5.0  # flat over the 4 solver traces
    assert out["train/agg/all/solver/num_turns/max"] == 8.0  # a real trace, not an episode mean
    assert out["train/agg/all/solver/reward/mean"] == 0.5
    assert out["train/agg/all/proposer/is_truncated/mean"] == 0.0
    assert "train/agg/all/proposer/is_truncated/p90" not in out  # rates emit /mean only
    assert "train/agg/all/reward/mean" not in out  # reward never pools across agents


def test_agent_metrics_are_flat_over_traces():
    """Inside a seat the trace is the unit of aggregation, so an uneven fan-out (one solver trace
    from this episode, three from that) never reweights anything: every agent-level metric is the
    plain figure over that agent's rollouts."""
    rollouts = [
        mk(agent_name="solver", episode_id="e1", is_truncated=True, reward=1.0),
        *[mk(agent_name="solver", episode_id="e2", is_truncated=False, reward=0.0) for _ in range(3)],
    ]
    out = train_episodes(rollouts).metrics.to_wandb(prefix="train/agg", subset="all")
    assert out["train/agg/all/solver/is_truncated/mean"] == 0.25  # 1 of 4 traces, not (1.0 + 0.0) / 2
    assert out["train/agg/all/solver/is_completed/mean"] == 1.0
    assert out["train/agg/all/solver/is_trainable/mean"] == 1.0  # sibling rates agree
    assert out["train/agg/all/solver/reward/mean"] == 0.25  # 1 of 4 traces scored, not (1.0 + 0.0) / 2


def test_boolean_rates_and_error_breakdown_all_only():
    rc = train_episodes(
        [
            mk(is_truncated=True),
            mk(has_error=True, error_type="ProviderError"),
            mk(is_admitted=False),
            mk(dropped="judge: outcome=task_defect"),
        ]
    )
    out = rc.metrics.to_wandb(prefix="train/agg", subset="all")
    assert out["train/agg/all/agent/is_truncated/mean"] == 1 / 4
    assert out["train/agg/all/agent/is_completed/mean"] == 1.0
    assert out["train/agg/all/agent/has_error/mean"] == 1 / 4
    assert out["train/agg/all/agent/error/ProviderError"] == 1  # error-type breakdown by count
    # a dropped trace is not an error; it gets its own rate and per-reason count
    assert out["train/agg/all/agent/dropped/mean"] == 1 / 4
    assert out["train/agg/all/agent/dropped/judge: outcome=task_defect"] == 1
    assert not any("no_response" in k for k in out)  # removed metric
    # error and drop breakdowns are structurally empty on effective, so emitted on `all` only
    eff = rc.effective.metrics.to_wandb(prefix="train/agg", subset="effective")
    assert not any(k.endswith("/has_error/mean") or "/error/" in k or "/dropped" in k for k in eff)
    assert len(rc.effective.records) == 1


def test_solve_rates():
    groups = {"A": [1.0, 1.0], "B": [0.0, 0.0], "C": [1.0, 0.0], "D": [1.0, 0.0]}  # all / none / some / some
    out = train_wandb([mk(reward=r, group_id=g) for g, rs in groups.items() for r in rs])
    rates = (
        out["train/agg/all/agent/solved_all"],
        out["train/agg/all/agent/solved_none"],
        out["train/agg/all/agent/solved_some"],
    )
    assert rates == (0.25, 0.25, 0.5)


def test_solve_rates_with_correctness_threshold():
    continuous = {
        "all_high": [0.95, 0.98],
        "boundary": [0.8, 0.85],
        "all_low": [0.05, 0.02],
        "mixed": [0.5, 0.9],
    }
    episodes = [mk(reward=r, group_id=g, env_name="cont") for g, rs in continuous.items() for r in rs]

    # Without a threshold, continuous-reward groups have no verdict and are skipped.
    default_out = train_episodes(episodes).metrics.to_wandb(prefix="train/agg", subset="all")
    assert not any("solved_" in key for key in default_out)

    # With a threshold, all_high + boundary -> solved_all, all_low -> solved_none, mixed -> solved_some.
    threshold_out = TrainEpisodes(
        episodes,
        {ep.traces[0].id for ep in episodes},
        {ep.id for ep in episodes},
        correctness_thresholds={"cont": 0.8},
    ).metrics.to_wandb(prefix="train/agg", subset="all")
    assert (
        threshold_out["train/agg/all/agent/solved_all"],
        threshold_out["train/agg/all/agent/solved_none"],
        threshold_out["train/agg/all/agent/solved_some"],
    ) == (0.5, 0.25, 0.25)


def test_correctness_threshold_defers_to_passed_and_errored_traces():
    # An env-provided verdict wins over the reward threshold.
    passed_group = [mk(reward=0.95, passed=False, group_id="p"), mk(reward=0.2, passed=True, group_id="p")]
    out = TrainEpisodes(
        passed_group,
        {ep.traces[0].id for ep in passed_group},
        {ep.id for ep in passed_group},
        correctness_thresholds={"env": 0.8},
    ).metrics.to_wandb(prefix="train/agg", subset="all")
    assert out["train/agg/all/agent/solved_some"] == 1.0

    # A trace that errored before the env judged it did not pass, however high its reward.
    error_group = [mk(reward=0.95, has_error=True, group_id="e"), mk(reward=0.9, group_id="e")]
    out = TrainEpisodes(
        error_group,
        {ep.traces[0].id for ep in error_group},
        {ep.id for ep in error_group},
        correctness_thresholds={"env": 0.8},
    ).metrics.to_wandb(prefix="train/agg", subset="all")
    assert out["train/agg/all/agent/solved_some"] == 1.0

    # When every trace in a group errored without an env verdict, the group is skipped even with a threshold.
    all_errored = [mk(reward=0.95, has_error=True, group_id="ae"), mk(reward=0.0, has_error=True, group_id="ae")]
    out = TrainEpisodes(
        all_errored,
        {ep.traces[0].id for ep in all_errored},
        {ep.id for ep in all_errored},
        correctness_thresholds={"env": 0.8},
    ).metrics.to_wandb(prefix="train/agg", subset="all")
    assert not any("solved_" in key for key in out)


def test_solve_rates_mixed_env_thresholds_and_rollout_window():
    mixed_episodes = [
        mk(reward=0.85, group_id="m0", env_name="math"),
        mk(reward=0.90, group_id="m0", env_name="math"),  # >= 0.8 -> solved_all
        mk(reward=0.45, group_id="c0", env_name="code"),
        mk(reward=0.40, group_id="c0", env_name="code"),  # < 0.5 -> solved_none
        mk(reward=1.0, group_id="b0", env_name="binary"),
        mk(reward=0.0, group_id="b0", env_name="binary"),  # None (binary) -> solved_some
    ]
    thresholds = {"math": 0.8, "code": 0.5, "binary": None}
    batch = TrainEpisodes(
        mixed_episodes,
        {ep.traces[0].id for ep in mixed_episodes},
        {ep.id for ep in mixed_episodes},
        correctness_thresholds=thresholds,
    )
    agg = batch.metrics.to_wandb(prefix="train/agg", subset="all")
    assert (
        agg["train/agg/all/agent/solved_all"],
        agg["train/agg/all/agent/solved_none"],
        agg["train/agg/all/agent/solved_some"],
    ) == pytest.approx((1 / 3, 1 / 3, 1 / 3))

    # .effective must retain correctness_thresholds when sliced.
    eff_all = batch.effective.metrics.to_wandb(prefix="train/agg", subset="all")
    assert (
        eff_all["train/agg/all/agent/solved_all"],
        eff_all["train/agg/all/agent/solved_none"],
        eff_all["train/agg/all/agent/solved_some"],
    ) == pytest.approx((1 / 3, 1 / 3, 1 / 3))

    window = RolloutWindow()
    for env_name, env_episodes in batch.by_env().items():
        window.observe(env_episodes, [], None, env_name=env_name, queued_trace_ids=set())
    window_out = window.metrics.to_dict()
    assert window_out["train/agg/all/agent/solved_all"] == pytest.approx(1 / 3)
    assert window_out["train/agg/all/agent/solved_none"] == pytest.approx(1 / 3)
    assert window_out["train/agg/all/agent/solved_some"] == pytest.approx(1 / 3)
    assert window_out["train/math/all/agent/solved_all"] == 1.0
    assert window_out["train/code/all/agent/solved_none"] == 1.0
    assert window_out["train/binary/all/agent/solved_some"] == 1.0


def test_stop_condition_breakdown():
    truncated = [mk(is_truncated=True, stop_condition=c) for c in ("length", "max_turns", "prompt_too_long")]
    out = train_wandb(truncated + [mk(stop_condition=None)])
    assert out["train/agg/all/agent/stop_condition/generation_truncated"] == 0.5  # truncated & not prompt_too_long
    assert out["train/agg/all/agent/stop_condition/length"] == 1 / 3  # over the 3 recorded conditions
    assert out["train/agg/all/agent/stop_condition/prompt_too_long"] == 1 / 3


def test_nested_metrics_and_rewards():
    rollouts = [
        mk(metrics={"acc": 1.0}, rewards={"correct": vf.Reward(score=1.0), "format": vf.Reward(score=0.0)}),
        mk(metrics={"acc": 3.0, "fmt": 5.0}, rewards={"correct": vf.Reward(score=0.0), "format": vf.Reward(score=1.0)}),
        # scoring failed after seeding: unscored (None) entries count as 0.0 on `all`
        mk(has_error=True, metrics={"acc": None}, rewards={"correct": None, "format": None}),
    ]
    rc = train_episodes(rollouts)
    m = rc.metrics
    agent = m.by_agent()["agent"]
    assert agent.metrics["acc"].mean() == pytest.approx(4 / 3)  # nested group access
    assert agent.rewards["correct"].mean() == pytest.approx(1 / 3)
    out = m.to_wandb(prefix="train/agg", subset="all")
    assert out["train/agg/all/agent/metrics/acc/mean"] == pytest.approx(4 / 3)
    assert out["train/agg/all/agent/metrics/fmt/mean"] == 5.0  # single reporter
    assert out["train/agg/all/agent/rewards/format/mean"] == pytest.approx(1 / 3)
    # effective drops the errored rollout, so its seeds don't dilute the effective means
    eff = rc.effective.metrics.to_wandb(prefix="train/agg", subset="effective")
    assert eff["train/agg/effective/agent/metrics/acc/mean"] == 2.0
    assert eff["train/agg/effective/agent/rewards/format/mean"] == 0.5
    # cross-env agg: another env's unscored trace carries different keys, so it can't dilute these
    other = mk(env_name="other", has_error=True, rewards={"solved": None})
    agg = train_episodes(rollouts + [other]).metrics.to_wandb(prefix="train/agg", subset="all")
    assert agg["train/agg/all/agent/rewards/format/mean"] == pytest.approx(1 / 3)
    assert agg["train/agg/all/agent/rewards/solved/mean"] == 0.0


def test_nested_timing():
    m = train_episodes(
        [mk(setup=1.0, agent=2.0, agent_model=1.5, agent_harness=0.5, finalize=0.5, scoring=0.5)]
    ).metrics
    timing = m.by_agent()["agent"].timing
    assert timing.setup.mean() == 1.0 and timing.total.mean() == 4.0  # total sums all four phases
    assert timing.agent_model.mean() == 1.5 and timing.agent_harness.mean() == 0.5
    out = m.to_wandb(prefix="train/agg", subset="all")
    assert out["train/agg/all/agent/timing/setup/mean"] == 1.0
    assert out["train/agg/all/agent/timing/total/mean"] == 4.0
    assert out["train/agg/all/agent/timing/agent/model/mean"] == 1.5
    assert out["train/agg/all/agent/timing/agent/harness/mean"] == 0.5


def test_shaped_reward_in_all_and_effective_views():
    """Shaped reward aggregates like reward, per agent, over the rollouts that carry one."""
    rollouts = [
        mk(reward=1.0, shaped_reward=0.9, env_name="a"),
        mk(reward=0.0, shaped_reward=-0.4, env_name="a"),
        mk(reward=0.0, has_error=True, env_name="a"),  # never scored
        mk(reward=1.0, shaped_reward=0.7, env_name="b", is_admitted=False),
        mk(reward=1.0, agent_name="judge", trainable=False, env_name="b"),
    ]
    episodes = train_episodes(rollouts)
    window = RolloutWindow()
    for env_name, env_episodes in episodes.by_env().items():
        window.observe(env_episodes, [], None, env_name=env_name, queued_trace_ids=set())
    out = window.metrics.to_dict()
    assert out["train/agg/all/agent/shaped_reward/mean"] == pytest.approx(0.4)
    assert out["train/agg/all/agent/reward/mean"] == 0.5
    assert out["train/a/all/agent/shaped_reward/mean"] == pytest.approx(0.25)
    assert out["train/b/all/agent/shaped_reward/max"] == pytest.approx(0.7)
    effective = episodes.effective
    out = effective.metrics.to_wandb(prefix="train/agg", subset="effective")
    assert out["train/agg/effective/agent/shaped_reward/mean"] == pytest.approx(0.25)
    assert out["train/agg/effective/agent/shaped_reward/min"] == -0.4
    assert out["train/agg/effective/agent/shaped_reward/max"] == 0.9
    out = effective.by_env()["a"].metrics.to_wandb(prefix="train/a", subset="effective")
    assert out["train/a/effective/agent/shaped_reward/p90"] == pytest.approx(0.77)
    assert not any("judge/shaped_reward" in key for key in train_wandb(rollouts))


def test_train_only_metrics_absent_from_eval():
    rollouts = [
        mk(is_trainable=True, is_admitted=False),
        mk(is_trainable=False),
    ]
    out = train_wandb(rollouts)
    assert out["train/agg/all/agent/is_trainable/mean"] == 0.5
    assert out["train/agg/all/agent/is_admitted/mean"] == 0.5
    assert "train/agg/all/is_trainable/mean" not in out  # pipeline verdicts are per-trace
    eval_out = EvalEpisodes(rollouts, group_size=2).metrics.to_wandb(prefix="eval/x", subset="all")
    assert not any("is_trainable" in key or "is_admitted" in key for key in eval_out)


def test_eval_avg_at_k_and_pass_k():
    binary = EvalEpisodes([mk(reward=1.0, group_id="g0"), mk(reward=0.0, group_id="g0")], group_size=2)
    eff = binary.effective.metrics.to_wandb(prefix="eval/x", subset="effective")
    assert eff["eval/x/effective/agent/avg@2"] == 0.5  # k is the configured episode group size
    assert "eval/x/effective/avg@2" not in eff  # scores are per-agent, never pooled
    assert eff["eval/x/effective/agent/pass@1"] == 0.5 and eff["eval/x/effective/agent/pass^2"] == 0.0
    all_out = binary.metrics.to_wandb(prefix="eval/x", subset="all")
    assert all_out["eval/x/all/agent/avg@2"] == 0.5
    assert not any("pass@" in k or "pass^" in k for k in all_out)  # pass@k effective-only
    signed = EvalEpisodes(
        [mk(reward=-0.3, passed=True, group_id="g0"), mk(reward=2.0, passed=True, group_id="g0")], group_size=2
    )
    assert (
        signed.effective.metrics.to_wandb(prefix="eval/x", subset="effective")["eval/x/effective/agent/pass^2"] == 1.0
    )

    multi_agent = EvalEpisodes(
        [
            combine(mk(agent_name="proposer"), mk(agent_name="solver"), mk(agent_name="solver")),
            combine(mk(agent_name="proposer"), mk(agent_name="solver"), mk(agent_name="solver")),
        ],
        group_size=2,
    )
    multi_agent_out = multi_agent.metrics.to_wandb(prefix="eval/x", subset="all")
    assert "eval/x/all/proposer/avg@2" in multi_agent_out
    assert "eval/x/all/solver/avg@2" in multi_agent_out
    assert not any("avg@4" in key for key in multi_agent_out)


def test_compute_pass_metrics_matches_closed_form():
    out = compute_pass_metrics([True, True, False, False])  # n=4, c=2
    assert out["pass@1"] == 1.0 - math.comb(2, 1) / math.comb(4, 1)
    assert out["pass@2"] == 1.0 - math.comb(2, 2) / math.comb(4, 2)
    assert out["pass^2"] == math.comb(2, 2) / math.comb(4, 2)
    assert set(out) == {"pass@1", "pass@2", "pass@4", "pass^1", "pass^2", "pass^4"}


def test_eval_accumulator_matches_eval_episodes():
    import prime_runs as pr
    from verifiers.v1.trace import EvalWorkInfo, PolicySpan, TrainRunInfo

    from prime_rl.orchestrator.metrics import dispatch_failure_metrics
    from prime_rl.orchestrator.types import DispatchFailure

    episodes = [
        mk(reward=1.0, group_id="g0", metrics={"acc": 1.0}, rewards={"correct": vf.Reward(score=1.0)}),
        mk(reward=0.0, group_id="g0", is_truncated=True, stop_condition="length", metrics={"acc": 0.0}),
        mk(reward=0.0, group_id="g1", has_error=True, error_type="TimeoutError", is_timeout=True),
        mk(reward=1.0, group_id="g1", dropped="task_defect"),
        combine(
            mk(reward=1.0, group_id="g2", agent_name="solver"),
            mk(reward=0.0, group_id="g2", agent_name="judge", trainable=False),
        ),
    ]
    for ep in episodes:
        ep.run = TrainRunInfo(id="r", work=EvalWorkInfo(step=0, policy=PolicySpan(start=2, end=2)))

    failures = [
        DispatchFailure(
            kind="eval",
            env_name="x",
            group_id="gf",
            step=0,
            policy_version=1,
            task_type="Task",
            task_key="k",
            task_hash="h",
            error=vf.Error(type="RuntimeError", message="boom"),
        )
    ]

    acc = EvalAccumulator("x", group_size=2)
    for ep in episodes:
        acc.add_episode(ep)
    for failure in failures:
        acc.add_failure(failure)
    acc.add_cancellation(1)

    ref = EvalEpisodes(episodes, group_size=2)
    ref_eff = ref.effective
    total = len(episodes) + len(failures) + 1
    expected = (
        ref.metrics.to_wandb(prefix="eval/x", subset="all")
        | ref_eff.metrics.to_wandb(prefix="eval/x", subset="effective")
        | dispatch_failure_metrics(failures, prefix="eval/x/all", total_attempts=total)
        | {"eval/x/all/cancelled/count": 1.0, "eval/x/all/cancelled/mean": 1 / total}
    )

    got = acc.to_wandb()
    assert set(got) == set(expected)
    for key, value in expected.items():
        assert got[key] == pytest.approx(value)

    assert acc.prime_summary() == pr.metrics.from_episodes(episodes)
    assert acc.policy_versions == {1, 2}
    assert acc.effective_trace_ids == [record.trace.id for record in ref_eff.records]


def test_solve_rates_and_pass_at_k_follow_passed_for_any_reward_range():
    groups = {"A": [(2.0, True), (-1.0, True)], "B": [(-0.5, False), (-0.1, False)], "C": [(3.0, True), (0.0, False)]}
    out = train_wandb([mk(reward=r, passed=p, group_id=g) for g, rs in groups.items() for r, p in rs])
    rates = (
        out["train/agg/all/agent/solved_all"],
        out["train/agg/all/agent/solved_none"],
        out["train/agg/all/agent/solved_some"],
    )
    assert rates == pytest.approx((1 / 3, 1 / 3, 1 / 3))
    assert compute_pass_metrics([True, False]) == {"pass@1": 0.5, "pass^1": 0.5, "pass@2": 1.0, "pass^2": 0.0}


def test_groups_without_a_verdict_are_inferred_only_from_binary_rewards():
    binary = [mk(reward=1.0, group_id="A"), mk(reward=0.0, group_id="A")]  # inferred: solved some
    unknown = [mk(reward=0.7, group_id="B"), mk(reward=0.2, group_id="B")]  # no verdict: skipped
    out = train_wandb(binary + unknown)
    assert out["train/agg/all/agent/solved_some"] == 1.0
    assert group_passed([None, None], [1.0, 0.0]) == [True, False]
    assert group_passed([None, True], [0.7, 0.2]) is None
    assert group_passed([False, True], [0.7, 0.2]) == [False, True]


def test_an_errored_trace_does_not_hide_its_siblings_verdicts():
    group = [
        mk(reward=0.7, passed=True, group_id="A"),
        mk(reward=0.4, passed=False, group_id="A"),
        mk(reward=0.0, has_error=True, group_id="A"),  # failed before the env judged it
    ]
    out = train_wandb(group)
    assert out["train/agg/all/agent/solved_some"] == 1.0


def test_an_errored_trace_keeps_the_verdict_the_env_gave_it():
    # e.g. a rollout the env scored as solved, then marked errored by a later timeout
    group = [mk(reward=0.7, passed=True, group_id="A"), mk(reward=0.8, passed=True, has_error=True, group_id="A")]
    out = train_wandb(group)
    assert out["train/agg/all/agent/solved_all"] == 1.0


def test_eval_solve_rates_with_correctness_threshold():
    from verifiers.v1.trace import EvalWorkInfo, PolicySpan, TrainRunInfo

    from prime_rl.configs.components.orchestrator.sources import EvalSourceConfig
    from prime_rl.orchestrator.eval_sink import EvalSink
    from prime_rl.orchestrator.metrics import dispatch_failure_metrics

    episodes = [
        mk(reward=0.85, group_id="g0"),
        mk(reward=0.90, group_id="g0"),  # solved_all
        mk(reward=0.20, group_id="g1"),
        mk(reward=0.79, group_id="g1"),  # solved_none
    ]
    for ep in episodes:
        ep.run = TrainRunInfo(id="r", work=EvalWorkInfo(step=0, policy=PolicySpan(start=2, end=2)))
    acc = EvalAccumulator("x", group_size=2, correctness_threshold=0.8)
    for ep in episodes:
        acc.add_episode(ep)
    ref = EvalEpisodes(episodes, group_size=2, correctness_threshold=0.8)
    got = acc.to_wandb()
    expected = (
        ref.metrics.to_wandb(prefix="eval/x", subset="all")
        | ref.effective.metrics.to_wandb(prefix="eval/x", subset="effective")
        | dispatch_failure_metrics([], prefix="eval/x/all", total_attempts=len(episodes))
    )
    assert got == pytest.approx(expected)
    assert got["eval/x/all/agent/solved_all"] == 0.5
    assert got["eval/x/all/agent/solved_none"] == 0.5
    assert got["eval/x/all/agent/solved_some"] == 0.0
    # pass@k keeps reading Trace.passed / binary rewards, not the solve threshold.
    assert not any("pass@" in key or "pass^" in key for key in got)

    eval_cfg = EvalSourceConfig(name="x", env={"id": "single-agent"}, group_size=2, correctness_threshold=0.8)
    sink = EvalSink(eval_envs=SimpleNamespace(get=lambda name: SimpleNamespace(config=eval_cfg, examples=[1, 2])))
    assert sink._accumulator(("x", 0)).correctness_threshold == 0.8

    # All-errored unjudged eval groups are skipped even when correctness_threshold is set.
    all_errored_eval = [mk(reward=0.95, has_error=True, group_id="ae"), mk(reward=0.0, has_error=True, group_id="ae")]
    for ep in all_errored_eval:
        ep.run = TrainRunInfo(id="r", work=EvalWorkInfo(step=0, policy=PolicySpan(start=2, end=2)))
    err_acc = EvalAccumulator("x", group_size=2, correctness_threshold=0.8)
    for ep in all_errored_eval:
        err_acc.add_episode(ep)
    assert not any("solved_" in key for key in err_acc.to_wandb())
