from types import SimpleNamespace

import pytest

from prime_rl.orchestrator.concurrency import LOAD_WINDOW_POLLS, EngineLoadSample
from prime_rl.orchestrator.engine_demand import EngineDemand
from prime_rl.orchestrator.trainer_capacity import TrainerCapacity

STEP_SECONDS = 100.0


class Run:
    """Engines that generate ``throughput`` tokens per second, and a trainer that is busy ``busy`` of each step."""

    def __init__(self, engines: dict[str, str | None], ranks: int = 1):
        self.concurrency = SimpleNamespace(
            turnover=0.0,
            saturated=None,
            saturated_throughput=None,
            tried_share=1.0,
            max_inflight=100,
            get_inflight=lambda: self.inflight,
            engines_changed=lambda: None,
        )
        self.trainer = TrainerCapacity()
        self.demand = EngineDemand(self.concurrency, self.trainer)
        self.engines = engines
        self.ranks = ranks
        self.inflight = 100
        self.now = 0.0

    def poll(self, tokens: float = 0.0) -> None:
        decode = [engine for engine, role in self.engines.items() if role != "prefill"]
        each = int(tokens / len(decode) / self.ranks)
        self.demand.observe(
            [
                EngineLoadSample(f"{engine}.{rank}", role, None, None, 0, generation_tokens_delta=each, group=engine)
                for engine, role in self.engines.items()
                for rank in range(self.ranks)
            ]
        )

    def steps(self, count: int, *, throughput: float, busy: float) -> None:
        for _ in range(count):
            self.poll(throughput * STEP_SECONDS)
            self.concurrency.turnover += 1
            self.now += STEP_SECONDS
            self.trainer.shipped(64, requested_at=self.now - STEP_SECONDS * (1 - busy), now=self.now)
            self.demand.shipped()


@pytest.mark.parametrize(
    ("busy", "saturated", "full", "wanted"),
    [
        (0.8, True, 400, {"server": 5}),  # the trainer waits for full engines
        (0.1, True, 400, {"server": 8}),  # far too few: double, then measure again
        (0.8, False, None, {}),  # it waits, but the engines have room or the environment is slow
        (1.0, True, 400, {"server": 4}),  # just right
        (1.0, False, 600, {"server": 3}),  # two thirds of what the engines can give
        (1.0, False, 4000, {"server": 3}),  # far too many: a quarter, then measure again
        (1.0, False, None, {"server": 3}),  # never full, so no measured capacity: one fewer
    ],
)
def test_engines_follow_what_the_trainer_takes(busy, saturated, full, wanted):
    run = Run({f"server{i}": None for i in range(4)})
    run.concurrency.saturated, run.concurrency.saturated_throughput = saturated, full
    run.steps(8, throughput=400, busy=busy)
    assert run.demand.wanted == wanted


@pytest.mark.parametrize(("engines", "ranks", "wanted"), [(1, 1, 1), (2, 1, 1), (3, 1, 2), (8, 1, 6), (2, 8, 1)])
def test_a_small_pool_shrinks_too(engines, ranks, wanted):
    run = Run({f"server{i}": None for i in range(engines)}, ranks)
    run.concurrency.saturated, run.concurrency.saturated_throughput = True, 1000 * engines
    run.steps(8, throughput=100, busy=1.0)
    assert run.demand.wanted == {"server": wanted}


@pytest.mark.parametrize(("inflight", "wanted"), [(100, {}), (20, {"server": 3})])
def test_a_cap_that_never_binds_shows_room(inflight, wanted):
    run = Run({f"server{i}": None for i in range(4)})
    run.inflight = inflight
    run.steps(8, throughput=400, busy=1.0)
    assert run.demand.wanted == wanted


@pytest.mark.parametrize(("busy", "wanted"), [(0.8, {}), (0.5, {"server": 7})])
def test_a_wait_that_the_controllers_trial_explains_asks_for_nothing(busy, wanted):
    run = Run({f"server{i}": None for i in range(4)})
    run.concurrency.saturated, run.concurrency.saturated_throughput = True, 400
    run.concurrency.tried_share = 0.85
    run.steps(8, throughput=400, busy=busy)
    assert run.demand.wanted == wanted


def test_each_role_grows_by_the_load():
    run = Run({"prefill0": "prefill", "decode0": "decode", "decode1": "decode", "decode2": "decode"})
    run.concurrency.saturated, run.concurrency.saturated_throughput = True, 400
    run.steps(8, throughput=400, busy=0.7)
    assert run.demand.wanted == {"prefill": 2, "decode": 5}


def test_a_cut_that_starves_the_trainer_is_taken_back():
    run = Run({f"server{i}": None for i in range(4)})
    run.concurrency.saturated = False
    run.steps(8, throughput=400, busy=1.0)
    assert run.demand.wanted == {"server": 3}
    run.engines = {f"server{i}": None for i in range(3)}
    run.concurrency.saturated = None  # the cap is at its configured maximum: nothing to measure
    for _ in range(LOAD_WINDOW_POLLS):
        run.poll()
    run.steps(8, throughput=300, busy=0.75)
    assert run.demand.wanted == {"server": 4}
    run.engines = {f"server{i}": None for i in range(4)}
    run.concurrency.saturated = False
    run.steps(8, throughput=400, busy=1.0)
    assert run.demand.wanted == {"server": 4}  # now known to be needed


def test_a_cut_stands_while_its_engines_would_do():
    run = Run({f"server{i}": None for i in range(6)})
    run.concurrency.saturated, run.concurrency.saturated_throughput = False, 600
    for throughput, wanted in [(414, 5), (474, 5), (570, 6)]:
        run.steps(8, throughput=throughput, busy=1.0)
        assert run.demand.wanted == {"server": wanted}


def test_more_engines_stay_wanted_until_there_is_room_to_spare():
    run = Run({f"server{i}": None for i in range(4)})
    run.concurrency.saturated, run.concurrency.saturated_throughput = True, 400
    for throughput, busy, wanted in [(400, 0.95, 4), (400, 0.85, 5), (400, 0.7, 5), (380, 1.0, 5), (350, 1.0, 4)]:
        run.steps(8, throughput=throughput, busy=busy)
        assert run.demand.wanted == {"server": wanted}


def test_the_number_stands_until_a_changed_set_of_engines_is_measured():
    run = Run({f"server{i}": None for i in range(4)})
    run.concurrency.saturated, run.concurrency.saturated_throughput = True, 400
    run.steps(8, throughput=400, busy=0.8)
    run.engines = {f"server{i}": None for i in range(3)}
    run.poll()  # a failed scrape is not an engine that left
    assert len(run.demand.engines) == 4
    for _ in range(LOAD_WINDOW_POLLS):
        run.poll()
    assert len(run.demand.engines) == 3
    run.steps(2, throughput=300, busy=1.0)
    assert run.demand.wanted == {"server": 5}
