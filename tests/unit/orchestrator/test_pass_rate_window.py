import itertools
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from prime_rl.configs.components.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.algo.base import pass_rate
from prime_rl.orchestrator.train_sink import skip_reason
from prime_rl.utils.diff import diff_config

REWARDS = (-1.0, 0.0, 0.5, 1.0, 1.5)


def group(*rewards: float, passed: tuple[bool | None, ...] | None = None) -> list[SimpleNamespace]:
    verdicts = passed or (None,) * len(rewards)
    return [SimpleNamespace(reward=reward, passed=verdict) for reward, verdict in zip(rewards, verdicts)]


def reason_for(traces, *, skip_uniform_reward=True, window=(0.0, 1.0)):
    return skip_reason(
        traces,
        skip_uniform_reward=skip_uniform_reward,
        min_pass_rate=window[0],
        max_pass_rate=window[1],
        env_name="test",
    )


@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_default_window_skips_only_uniform_rewards(size):
    for rewards in itertools.product(REWARDS, repeat=size):
        traces = group(*rewards)
        expected = "uniform reward" if len(set(rewards)) == 1 else None
        assert reason_for(traces) == expected, rewards
        assert reason_for(traces, skip_uniform_reward=False) is None


@pytest.mark.parametrize("skip_uniform_reward", [True, False])
def test_window_keeps_4_to_12_of_16(skip_uniform_reward):
    for passed in range(17):
        traces = group(*[1.0] * passed, *[0.0] * (16 - passed))
        reason = reason_for(traces, skip_uniform_reward=skip_uniform_reward, window=(0.2, 0.8))
        if 4 <= passed <= 12:
            assert reason is None
        elif skip_uniform_reward and passed in (0, 16):
            assert reason == "uniform reward"
        else:
            assert reason == ("below min_pass_rate" if passed < 4 else "above max_pass_rate")


@pytest.mark.parametrize(
    ("rewards", "window", "reason"),
    [
        ((1.0, 0.0, 0.0), (1 / 3, 2 / 3), None),
        ((1.0, 1.0, 0.0), (1 / 3, 2 / 3), None),
        ((1.0, 0.0, 0.0, 0.0, 0.0), (0.3, 0.7), "below min_pass_rate"),
        ((1.0, 1.0, 1.0, 1.0, 0.0), (0.3, 0.7), "above max_pass_rate"),
        ((1.0, 0.0, 0.0, 0.0, 0.0), (0.2, 0.2), None),
        ((1.0, 0.0, 0.0, 0.0), (0.2, 0.2), "above max_pass_rate"),
    ],
)
def test_window_bounds_are_inclusive_fractions(rewards, window, reason):
    assert reason_for(group(*rewards), window=window) == reason


def test_window_counts_verdicts_not_rewards():
    # Partial credit passes here and a full reward does not: only the verdicts count.
    traces = group(0.5, 0.5, 1.0, 0.0, passed=(True, True, False, False))
    assert reason_for(traces, window=(0.5, 0.5)) is None
    assert reason_for(traces, window=(0.75, 1.0)) == "below min_pass_rate"


def test_window_warns_once_when_zero_passes_hide_above_ceiling_binary_rewards(monkeypatch):
    warnings = []
    monkeypatch.setattr("prime_rl.orchestrator.train_sink._WARNED_ZERO_PASSES", set())
    monkeypatch.setattr("prime_rl.orchestrator.train_sink.get_logger", lambda: SimpleNamespace(warning=warnings.append))
    window = (0.0, 0.75)
    rewards = (1.0,) * 13 + (0.0,) * 3
    assert reason_for(group(*rewards), window=window) == "above max_pass_rate"
    assert reason_for(group(*rewards[1:], 0.0, passed=(False,) * 16), window=window) is None
    assert not warnings

    traces = group(*rewards, passed=(False,) * 16)
    for _ in range(2):
        assert reason_for(traces, window=window) is None
    assert len(warnings) == 1
    assert "13/16" in warnings[0] and "Task.passed" in warnings[0]


def test_without_a_verdict_the_window_counts_reward_at_least_one():
    # 1 of 3 rewards is >= 1: inside [0.2, 0.4], below [0.5, 1.0].
    traces = group(0.5, 0.25, 1.0)
    assert reason_for(traces, window=(0.2, 0.4)) is None
    assert reason_for(traces, window=(0.5, 1.0)) == "below min_pass_rate"


def test_pass_rate_reads_verdicts():
    assert pass_rate(group(1.0, 0.0, 1.0, 0.0), "test") == 0.5  # inferred from 0/1 rewards
    assert pass_rate(group(-0.1, -0.2, -0.3, -0.4, passed=(True, False, False, False)), "test") == 0.25
    # no verdict: reward >= 1 passes, and a verdict the env gave still counts
    assert pass_rate(group(1.5, 0.99), "test") == 0.5
    assert pass_rate(group(1.5, 0.99, passed=(None, True)), "test") == 1.0


def orchestrator(train: dict) -> OrchestratorConfig:
    return OrchestratorConfig.model_validate({"train": train})


def source(**fields) -> dict:
    return {"env": {"taskset": {"id": "reverse-text"}}, **fields}


def test_window_defaults_to_everything():
    config = orchestrator({"source": [source()]})
    curriculum = config.train.source[0].curriculum
    assert (curriculum.min_pass_rate, curriculum.max_pass_rate) == (0.0, 1.0)


def test_sources_inherit_the_window_they_leave_unset():
    config = orchestrator(
        {
            "curriculum": {"min_pass_rate": 0.2, "max_pass_rate": 0.8},
            "source": [
                source(name="a"),
                source(name="b", curriculum={"max_pass_rate": 0.9, "sampler": {"type": "standard"}}),
            ],
        }
    )
    a, b = (source.curriculum for source in config.train.source)
    assert (a.min_pass_rate, a.max_pass_rate, a.sampler) == (0.2, 0.8, None)
    assert (b.min_pass_rate, b.max_pass_rate, b.sampler.type) == (0.2, 0.9, "standard")


@pytest.mark.parametrize(
    "fields",
    [
        {"min_pass_rate": 0.8, "max_pass_rate": 0.2},
        {"min_pass_rate": -0.1},
        {"max_pass_rate": 1.1},
    ],
)
def test_window_bounds_are_validated(fields):
    with pytest.raises(ValidationError):
        orchestrator({"source": [source(curriculum=fields)]})
    with pytest.raises(ValidationError):
        orchestrator({"curriculum": fields, "source": [source()]})


def test_window_may_be_a_single_point():
    config = orchestrator({"source": [source(curriculum={"min_pass_rate": 0.5, "max_pass_rate": 0.5})]})
    curriculum = config.train.source[0].curriculum
    assert curriculum.min_pass_rate == curriculum.max_pass_rate == 0.5


def test_only_the_window_of_a_source_curriculum_is_live():
    old = orchestrator({"source": [source()]})
    diff = diff_config(old, orchestrator({"source": [source(curriculum={"max_pass_rate": 0.85})]}))
    assert diff.frozen == []
    assert [change.path for change in diff.changes] == ["train.source[0].curriculum.max_pass_rate"]

    diff = diff_config(old, orchestrator({"source": [source(curriculum={"sampler": {"type": "standard"}})]}))
    assert diff.frozen == ["train.source[0].curriculum.sampler"]
