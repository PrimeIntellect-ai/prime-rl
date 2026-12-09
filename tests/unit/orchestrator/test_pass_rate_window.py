import itertools
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.algo.base import is_solved_all, is_solved_none, pass_rate
from prime_rl.orchestrator.train_sink import skip_reason

REWARDS = (-1.0, 0.0, 0.5, 1.0, 1.5)


def group(*rewards: float) -> list[SimpleNamespace]:
    return [SimpleNamespace(reward=reward) for reward in rewards]


@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_default_window_reproduces_the_solved_skip(size):
    for rewards in itertools.product(REWARDS, repeat=size):
        traces = group(*rewards)
        reason = skip_reason(traces, skip_solved=True, min_pass_rate=0.0, max_pass_rate=1.0)
        expected = "solved all" if is_solved_all(traces) else "solved none" if is_solved_none(traces) else None
        assert reason == expected, rewards
        assert skip_reason(traces, skip_solved=False, min_pass_rate=0.0, max_pass_rate=1.0) is None


@pytest.mark.parametrize("skip_solved", [True, False])
def test_window_keeps_4_to_12_of_16(skip_solved):
    for passed in range(17):
        traces = group(*[1.0] * passed, *[0.0] * (16 - passed))
        reason = skip_reason(traces, skip_solved=skip_solved, min_pass_rate=0.2, max_pass_rate=0.8)
        if 4 <= passed <= 12:
            assert reason is None
        elif skip_solved and passed == 0:
            assert reason == "solved none"
        elif skip_solved and passed == 16:
            assert reason == "solved all"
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
        # Only reward >= 1 counts as passed: partial credit does not.
        ((0.5, 0.5, 1.0, 0.0), (0.5, 1.0), "below min_pass_rate"),
    ],
)
def test_window_bounds_are_inclusive_fractions(rewards, window, reason):
    assert skip_reason(group(*rewards), skip_solved=True, min_pass_rate=window[0], max_pass_rate=window[1]) == reason


def test_pass_rate_counts_reward_at_least_one():
    assert pass_rate(group(1.0, 1.5, 0.99, 0.0)) == 0.5


def orchestrator(train: dict) -> OrchestratorConfig:
    return OrchestratorConfig.model_validate({"train": train})


def source(**fields) -> dict:
    return {"env": {"taskset": {"id": "reverse-text"}}, **fields}


def test_window_defaults_to_everything():
    config = orchestrator({"source": [source()]})
    assert (config.train.source[0].min_pass_rate, config.train.source[0].max_pass_rate) == (0.0, 1.0)


def test_sources_inherit_the_window_they_leave_unset():
    config = orchestrator(
        {
            "min_pass_rate": 0.2,
            "max_pass_rate": 0.8,
            "source": [source(name="a"), source(name="b", max_pass_rate=0.9)],
        }
    )
    a, b = config.train.source
    assert (a.min_pass_rate, a.max_pass_rate) == (0.2, 0.8)
    assert (b.min_pass_rate, b.max_pass_rate) == (0.2, 0.9)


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
        orchestrator({"source": [source(**fields)]})
    with pytest.raises(ValidationError):
        orchestrator({**fields, "source": [source()]})


def test_window_may_be_a_single_point():
    config = orchestrator({"source": [source(min_pass_rate=0.5, max_pass_rate=0.5)]})
    assert config.train.source[0].min_pass_rate == config.train.source[0].max_pass_rate == 0.5


def test_mixed_group_sizes_with_max_pass_rate_validate():
    config = OrchestratorConfig.model_validate(
        {
            "batch_size": 64,
            "train": {
                "max_pass_rate": 0.85,
                "source": [source(name="a", group_size=32), source(name="b", group_size=16)],
            },
        }
    )
    assert [(s.group_size, s.min_pass_rate, s.max_pass_rate) for s in config.train.source] == [
        (32, 0.0, 0.85),
        (16, 0.0, 0.85),
    ]
    # 27/32 = 0.84375 trains, 28/32 = 0.875 does not; 13/16 = 0.8125 trains, 14/16 = 0.875 does not.
    for size, kept in ((32, 27), (16, 13)):
        for passed in (kept, kept + 1):
            traces = group(*[1.0] * passed, *[0.0] * (size - passed))
            reason = skip_reason(traces, skip_solved=True, min_pass_rate=0.0, max_pass_rate=0.85)
            assert reason == (None if passed == kept else "above max_pass_rate")
