"""How many inference engines the run needs, for whatever starts and stops them (a Kubernetes autoscaler, a script).

The trainer sets the need: the tokens the engines generate for a step over the seconds the trainer is busy in it is the
rate at which it would never wait for its batch. What an engine can give is its share of the throughput at which the
concurrency controller last measured the engines saturated. The **load** is the one over the other:

- Above 1, the trainer waits for its batches although the engines are full: more engines, in proportion to the load. A
  trainer that waits while the engines still have room, or while the environment is what limits the rollouts, asks for
  none: they would not make it faster. What it asked for stands until the engines change or have ``LOAD_MARGIN`` spare.
- Below 1, fewer engines would feed the trainer too. The number falls only as far as leaves ``LOAD_MARGIN`` spare, and
  rises again only when that is used up. Engines that were never full have no measured capacity: the number falls one by
  one. A trainer that waits after a cut takes it back, and what the engines gave then is their capacity.

An engine is what starts and stops as one: a data-parallel group with all its ranks.

The number changes only on evidence from the engines that serve now: at least ``WINDOW_STEPS`` trainer steps and
``DWELL_SECONDS``, after the pool of a changed set of engines has turned over. Until then the last number stands, also
when an engine fails.
"""

import math
from collections import Counter, deque
from dataclasses import dataclass

from prometheus_client import CollectorRegistry, Gauge, start_http_server

from prime_rl.orchestrator.concurrency import (
    BINDING_FRACTION,
    DWELL_SECONDS,
    LOAD_WINDOW_POLLS,
    ConcurrencyController,
    EngineLoadSample,
)
from prime_rl.orchestrator.trainer_capacity import Step, TrainerCapacity
from prime_rl.utils.logger import get_logger

WINDOW_STEPS = 3
"""The need is averaged over at least this many trainer steps, and at least ``DWELL_SECONDS``."""

LOAD_MARGIN = 0.1
"""The trainer may wait this share of its time before the run asks for engines, and this much spare capacity stays when
it gives some back."""

GROWTH_MAX = 2.0
SHRINK_MAX = 0.75
"""The most and the fewest engines to ask for at once, as a multiple of those that serve (always at least one fewer).
Further out, the changed set is measured first."""


@dataclass(frozen=True)
class Served:
    """A trainer step, the tokens the engines generated in it, whether they were saturated (None: not known), and the
    share of the units in flight that the concurrency controller left them while it tried fewer."""

    step: Step
    tokens: int
    saturated: bool | None
    tried_share: float


class EngineDemand:
    def __init__(self, concurrency: ConcurrencyController, trainer: TrainerCapacity, port: int | None = None) -> None:
        self.concurrency = concurrency
        self.trainer = trainer
        # Role of each engine, and the polls since it last answered: a failed scrape is not an engine that left
        self.engines: dict[str, str] = {}
        self.silent: dict[str, int] = {}
        # The pool's turnover when the set of engines last changed, and whether the step since then is a whole one
        self.changed_turnover = 0.0
        self.whole_step = False
        self.tokens = 0
        # Units in flight and the cap on them, summed over the step's polls
        self.inflight = 0
        self.cap = 0
        self.steps: deque[Served] = deque()
        # Tokens per second of one saturated engine
        self.capacity: float | None = None
        self.load: float | None = None
        # Engines wanted per role, empty until the first verdict, and the engines that served when it asked for fewer
        self.wanted: dict[str, int] = {}
        self.cut_from: dict[str, int] | None = None
        self.gauge: Gauge | None = None
        if port is not None:
            registry = CollectorRegistry()
            self.gauge = Gauge("prime_rl_engines_wanted", "Engines the run needs", ["role"], registry=registry)
            start_http_server(port, registry=registry)

    def observe(self, samples: list[EngineLoadSample]) -> None:
        """One poll of the engines, after the concurrency controller has seen it."""
        if not samples:
            return
        self.tokens += sum(sample.generation_tokens_delta for sample in samples if sample.role != "prefill")
        self.inflight += self.concurrency.get_inflight()
        self.cap += self.concurrency.max_inflight
        known = set(self.engines)
        answered = {sample.group or sample.engine_id: sample.role or "server" for sample in samples}
        self.engines |= answered
        self.silent = {engine: 0 if engine in answered else self.silent.get(engine, 0) + 1 for engine in self.engines}
        for engine, polls in self.silent.items():
            if polls >= LOAD_WINDOW_POLLS:
                del self.engines[engine]
        if set(self.engines) != known:
            self.changed_turnover = self.concurrency.turnover
            self.whole_step = False
            self.steps.clear()
            self.concurrency.engines_changed()

    def shipped(self) -> None:
        """The trainer took a batch, which ``TrainerCapacity`` has recorded."""
        tokens, self.tokens = self.tokens, 0
        binds = self.inflight >= BINDING_FRACTION * self.cap
        self.inflight = self.cap = 0
        whole, self.whole_step = self.whole_step, self.concurrency.turnover - self.changed_turnover >= 1
        step = self.trainer.steps[-1] if self.trainer.steps else None
        if not whole or step is None or (self.steps and step is self.steps[-1].step):
            return
        saturated = self.concurrency.saturated
        if saturated is None and not binds:
            # The trainer takes less than the cap admits, so the controller has nothing to measure: there is room
            saturated = False
        self.steps.append(Served(step, tokens, saturated, self.concurrency.tried_share))
        seconds = sum(served.step.period for served in self.steps)
        while len(self.steps) > WINDOW_STEPS and seconds - self.steps[0].step.period >= DWELL_SECONDS:
            seconds -= self.steps.popleft().step.period
        measured = len(self.steps) >= WINDOW_STEPS and seconds >= DWELL_SECONDS
        if measured and len({served.saturated for served in self.steps}) == 1:
            self.judge()

    def judge(self) -> None:
        saturated = self.steps[-1].saturated
        engines = Counter(self.engines.values())
        period = sum(served.step.period for served in self.steps)
        busy = max(sum(served.step.busy for served in self.steps), 1e-9)
        tokens = sum(served.tokens for served in self.steps)
        waits = busy < (1 - LOAD_MARGIN) * period
        if self.concurrency.saturated_throughput is not None:
            self.capacity = self.concurrency.saturated_throughput / engines.total()
        if sum(self.wanted.values()) > engines.total() and self.capacity is not None:
            load = tokens / busy / (self.capacity * engines.total())
            if load > 1 - LOAD_MARGIN:
                # Asked for already. Noise does not take that back, or an engine could be stopped while it still starts
                self.load = load
                return
        if waits and self.cut_from is not None:
            if engines.total() < sum(self.cut_from.values()):
                self.capacity = tokens / period / engines.total()
            self.load = period / busy
            self.want(self.cut_from)
            return
        if saturated is None:
            return
        if waits:
            # The units that the controller left out on trial may be why the trainer waited
            load = period / busy * min(served.tried_share for served in self.steps)
            if not saturated or load * (1 - LOAD_MARGIN) <= 1:
                return
            self.load = load
            scale = min(self.load, GROWTH_MAX)
        elif self.capacity is not None:
            self.load = tokens / busy / (self.capacity * engines.total())
            scale = min(self.load * (1 + LOAD_MARGIN), 1.0)
        elif not saturated:
            largest = max(engines, key=engines.get)
            self.want({**engines, largest: max(engines[largest] - 1, 1)})
            return
        else:
            return
        wanted = {}
        for role, count in engines.items():
            fewest = max(min(math.ceil(count * SHRINK_MAX), count - 1), 1)
            # A twentieth of an engine is noise, not one engine more
            wanted[role] = max(math.ceil(count * scale - 0.05), fewest)
        if engines == self.cut_from and self.load * (1 - LOAD_MARGIN) * engines.total() <= sum(self.wanted.values()):
            # The engines left by the last cut would still do, as the trainer may wait a little. Noise does not undo it
            wanted = {role: min(count, self.wanted[role]) for role, count in wanted.items()}
        self.want(wanted)

    def want(self, wanted: dict[str, int]) -> None:
        if wanted != self.wanted:
            shown = ", ".join(f"{count} {role}" for role, count in sorted(wanted.items()))
            load = f"load {self.load:.2f}" if self.load is not None else "never saturated"
            get_logger().info(f"Engines wanted: {shown} (serving: {len(self.engines)}, {load})")
        self.wanted = wanted
        self.cut_from = dict(Counter(self.engines.values())) if sum(wanted.values()) < len(self.engines) else None
        if self.gauge is not None:
            for role, count in wanted.items():
                self.gauge.labels(role).set(count)

    def gauges(self) -> dict[str, float]:
        gauges = {f"engines/wanted/{role}": float(count) for role, count in self.wanted.items()}
        gauges["engines/serving"] = float(len(self.engines))
        if self.load is not None:
            gauges["engines/load"] = self.load
        return gauges
