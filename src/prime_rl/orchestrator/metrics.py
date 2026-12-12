"""Episode-native train and evaluation metrics."""

from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import chain, repeat
from math import isfinite
from typing import TYPE_CHECKING, Any, Literal

from prime_rl.orchestrator.algo.routing import is_trainable
from prime_rl.orchestrator.credit import trace_shaped_reward
from prime_rl.orchestrator.types import DispatchFailure, GroupCancellation
from prime_rl.orchestrator.utils import episode_env_name, episode_group_id, eval_work, pass_metrics_from_counts

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead, TraceHead

Subset = Literal["all", "effective"]


def dispatch_failure_metrics(failures: list[DispatchFailure], *, prefix: str, total_attempts: int) -> dict[str, float]:
    """Metrics for requests that failed outside the verifier episode boundary."""
    if total_attempts == 0:
        return {}
    out = {f"{prefix}/dispatch_failure/mean": len(failures) / total_attempts}
    error_types = [failure.error.type for failure in failures]
    out |= {
        f"{prefix}/dispatch_failure/{error_type}": float(error_types.count(error_type))
        for error_type in sorted(set(error_types))
    }
    return out


@dataclass(frozen=True)
class TraceRecord:
    """A trace joined with its episode and training selection state.
    ``cancelled`` marks episodes the pipeline voided (stale or shutdown) — a
    selection verdict disjoint from trace errors."""

    episode: EpisodeHead
    trace: TraceHead
    sampled: bool
    admitted: bool
    cancelled: bool


def _records(
    episodes: list[EpisodeHead],
    sampled_trace_ids: set[str],
    admitted: set[str],
    cancelled: set[str],
) -> list[TraceRecord]:
    return [
        TraceRecord(
            episode=episode,
            trace=trace,
            sampled=trace.id in sampled_trace_ids,
            admitted=episode.id in admitted,
            cancelled=episode.id in cancelled,
        )
        for episode in episodes
        for trace in episode.traces
    ]


class Stat:
    """A distribution with mean, extrema, and percentile accessors."""

    def __init__(self, values: list[float] | Any) -> None:
        self.values = values

    def mean(self) -> float:
        return sum(self.values) / len(self.values) if self.values else 0.0

    def max(self) -> float:
        return float(max(self.values)) if self.values else 0.0

    def min(self) -> float:
        return float(min(self.values)) if self.values else 0.0

    @staticmethod
    def _percentile(values: Sequence[float], q: float) -> float:
        if not values:
            return 0.0
        rank = q / 100 * (len(values) - 1)
        low = int(rank)
        high = min(low + 1, len(values) - 1)
        return float(values[low] + (values[high] - values[low]) * (rank - low))

    def percentile(self, q: float) -> float:
        return self._percentile(sorted(self.values), q)

    def p10(self) -> float:
        return self.percentile(10)

    def p90(self) -> float:
        return self.percentile(90)

    def to_dict(self, prefix: str) -> dict[str, float]:
        if not self.values:
            return {}
        if isinstance(self.values, array) and self.values.typecode == "d" and len(self.values) >= 4096:
            # Keep a large epoch's sort compact. Python's order for NaNs differs
            # from NumPy's, so preserve it when a metric is non-finite.
            import numpy as np

            ordered = self.values[:]
            view = np.frombuffer(ordered, dtype=np.float64)
            if np.isfinite(view).all():
                view.sort()
            else:
                ordered = sorted(self.values)
        else:
            ordered = sorted(self.values)
        # The compact sort already inspected every value and ruled out NaNs.
        # Keep Python's min/max semantics for the fallback path.
        low, high = (ordered[0], ordered[-1]) if isinstance(ordered, array) else (self.min(), self.max())
        return {
            f"{prefix}/mean": self.mean(),
            f"{prefix}/max": high,
            f"{prefix}/min": low,
            f"{prefix}/p10": self._percentile(ordered, 10),
            f"{prefix}/p90": self._percentile(ordered, 90),
        }


@dataclass
class MetricWindow:
    """Mergeable numeric observations, owned by a finite reporting window.

    Distributions retain compact float64 arrays for exact percentiles without per-float
    Python object overhead. Rate families share a denominator so categories absent from
    a group still count toward its total. No episode, trace, or error objects survive
    extraction.
    """

    distributions: dict[str, array] = field(default_factory=dict)
    counts: dict[str, float] = field(default_factory=dict)
    rates: dict[str, tuple[dict[str, float], int]] = field(default_factory=dict)

    def distribution(self, key: str, stat: Stat) -> None:
        self.distributions.setdefault(key, array("d")).extend(stat.values)

    def rate(self, prefix: str, counts: dict[str, float], total: int) -> None:
        current, denominator = self.rates.get(prefix, ({}, 0))
        for name, count in counts.items():
            current[name] = current.get(name, 0.0) + count
        self.rates[prefix] = (current, denominator + total)

    def count(self, key: str, value: float) -> None:
        self.counts[key] = self.counts.get(key, 0.0) + value

    def extend(self, other: MetricWindow) -> None:
        for key, values in other.distributions.items():
            self._extend_distribution(key, values)
        for key, value in other.counts.items():
            self.count(key, value)
        for prefix, (counts, total) in other.rates.items():
            self.rate(prefix, counts, total)

    def _extend_distribution(self, key: str, values: array) -> None:
        self.distributions.setdefault(key, array("d")).extend(values)

    def to_dict(self) -> dict[str, float]:
        out = dict(self.counts)
        for key, values in self.distributions.items():
            out |= Stat(values).to_dict(key)
        for prefix, (counts, total) in self.rates.items():
            out |= {
                f"{prefix}/{name}" if name else prefix: count / total if total else 0.0
                for name, count in counts.items()
            }
        return out


class _EvalWindow(MetricWindow):
    """Keep a constant series (e.g. unused phases, one-turn counts) as one
    value and its length. Promote it to an exact distribution on the first change."""

    def __init__(self) -> None:
        super().__init__()
        self.constants: dict[str, tuple[float, int]] = {}
        self.shared: dict[str, str] = {}

    def add_subsets(self, prefix: str, full: MetricWindow, effective: MetricWindow | None) -> None:
        """Share the two samples of a distribution until the first filtered
        observation. A later difference forks only that series, before appending."""
        if effective is None:
            # No trace or episode was filtered out. Only the all-trace
            # error/drop/cancellation rates and their counts differ.
            effective = MetricWindow()
            for key, rate in full.rates.items():
                if not key.endswith(("/has_error", "/cancelled", "/dropped")):
                    effective.rates[key.replace(f"{prefix}/all/", f"{prefix}/effective/", 1)] = rate
            for key, values in full.distributions.items():
                effective.distributions[key.replace(f"{prefix}/all/", f"{prefix}/effective/", 1)] = values
        for key, values in full.distributions.items():
            if not values:
                continue
            other = key.replace(f"{prefix}/all/", f"{prefix}/effective/", 1)
            if other not in self.shared and (key in self.distributions or key in self.constants):
                continue
            other_values = effective.distributions.get(other)
            if values is other_values or values == other_values:
                self.shared[other] = key
                del effective.distributions[other]
            elif self.shared.pop(other, None) is not None:
                if key in self.constants:
                    self.constants[other] = self.constants[key]
                else:
                    self.distributions[other] = self.distributions[key][:]
        self.extend(full)
        self.extend(effective)

    def _extend_distribution(self, key: str, values: array) -> None:
        if not values:
            return
        if key not in self.distributions:
            value, count = self.constants.get(key, (values[0], 0))
            if isfinite(value) and values.count(value) == len(values):
                self.constants[key] = value, count + len(values)
                return
            self.constants.pop(key, None)
            self.distributions[key] = array("d", [value]) * count
        self.distributions[key].extend(values)

    def mean(self, key: str) -> float:
        key = self.shared.get(key, key)
        if key in self.constants:
            value, count = self.constants[key]
            if value.is_integer() and abs(value) * count <= 2**53:
                return value or 0.0
            return sum(repeat(value, count)) / count
        return Stat(self.distributions.get(key, ())).mean()

    def to_dict(self) -> dict[str, float]:
        out = super().to_dict()
        for key, (value, _) in self.constants.items():
            out[f"{key}/mean"] = self.mean(key)
            for name in ("min", "max", "p10", "p90"):
                out[f"{key}/{name}"] = value
        for other, key in self.shared.items():
            for name in ("mean", "min", "max", "p10", "p90"):
                out[f"{other}/{name}"] = out[f"{key}/{name}"]
        return out


class StatGroup:
    def __init__(self, records: list[TraceRecord]) -> None:
        self.records = records

    @property
    def traces(self) -> list[TraceHead]:
        return [record.trace for record in self.records]

    def stats(self) -> dict[str, Stat]:
        raise NotImplementedError

    def __getitem__(self, name: str) -> Stat:
        return self.stats()[name]

    def to_dict(self, prefix: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for name, stat in self.stats().items():
            out |= stat.to_dict(f"{prefix}/{name}")
        return out


class TimingMetrics(StatGroup):
    PHASES = ("setup", "agent", "finalize", "scoring")

    @property
    def setup(self) -> Stat:
        return Stat([trace.timing.setup.duration for trace in self.traces])

    @property
    def agent(self) -> Stat:
        return Stat([trace.timing.agent.duration for trace in self.traces])

    @property
    def agent_model(self) -> Stat:
        return Stat([trace.timing.agent.model.duration for trace in self.traces])

    @property
    def agent_harness(self) -> Stat:
        return Stat([trace.timing.agent.harness.duration for trace in self.traces])

    @property
    def finalize(self) -> Stat:
        return Stat([trace.timing.finalize.duration for trace in self.traces])

    @property
    def scoring(self) -> Stat:
        return Stat([trace.timing.scoring.duration for trace in self.traces])

    @property
    def total(self) -> Stat:
        return Stat([sum(getattr(trace.timing, phase).duration for phase in self.PHASES) for trace in self.traces])

    def stats(self) -> dict[str, Stat]:
        return {
            **{phase: getattr(self, phase) for phase in self.PHASES},
            "agent/model": self.agent_model,
            "agent/harness": self.agent_harness,
            "total": self.total,
        }


class CustomMetrics(StatGroup):
    def __init__(
        self,
        records: list[TraceRecord],
        attr: str,
        value: Callable[[Any], float] = float,
    ) -> None:
        super().__init__(records)
        self.attr = attr
        self.value = value

    def stats(self) -> dict[str, Stat]:
        names = sorted({name for trace in self.traces for name in getattr(trace, self.attr)})
        return {
            name: Stat(
                [
                    self.value(scores[name]) if scores[name] is not None else 0.0
                    for trace in self.traces
                    if name in (scores := getattr(trace, self.attr))
                ]
            )
            for name in names
        }


class TraceMetrics(StatGroup):
    DISTRIBUTIONS = (
        "reward",
        "num_total_tokens",
        "num_input_tokens",
        "num_output_tokens",
        "num_turns",
        "num_branches",
    )
    RATES = ("is_truncated", "is_timeout", "is_completed")

    def stats(self) -> dict[str, Stat]:
        return {
            name: Stat([float(getattr(trace, name)) for trace in self.traces])
            for name in (*self.DISTRIBUTIONS, *self.RATES)
        }

    @property
    def shaped_reward(self) -> Stat:
        """The rewards the traces' advantages derive from, over the traces that have one."""
        return Stat([value for trace in self.traces if (value := trace_shaped_reward(trace)) is not None])

    @property
    def timing(self) -> TimingMetrics:
        return TimingMetrics(self.records)

    @property
    def metrics(self) -> CustomMetrics:
        return CustomMetrics(self.records, "metrics")

    @property
    def rewards(self) -> CustomMetrics:
        return CustomMetrics(self.records, "rewards", value=lambda reward: reward.value)

    @property
    def has_error(self) -> Stat:
        return Stat([float(trace.has_error) for trace in self.traces])

    @property
    def cancelled(self) -> Stat:
        """Pipeline cancellations (stale drop) — disjoint from errors."""
        return Stat([float(record.cancelled) for record in self.records])

    def error_types(self) -> dict[str, int]:
        types = [trace.last_error.type for trace in self.traces if trace.has_error and trace.last_error is not None]
        return {error_type: types.count(error_type) for error_type in sorted(set(types))}

    @property
    def is_dropped(self) -> Stat:
        return Stat([float(trace.is_dropped) for trace in self.traces])

    def drop_reasons(self) -> dict[str, int]:
        reasons = [trace.dropped for trace in self.traces if trace.dropped is not None]
        return {reason: reasons.count(reason) for reason in sorted(set(reasons))}

    def solve_rates(self) -> dict[str, float]:
        groups: dict = {}
        for record in self.records:
            groups.setdefault(episode_group_id(record.episode), []).append(record.trace)
        num_groups = len(groups)
        solved_none = sum(sum(trace.reward for trace in group) == 0 for group in groups.values())
        solved_all = sum(all(trace.reward == 1.0 for trace in group) for group in groups.values())
        return {
            "solved_none": solved_none / num_groups,
            "solved_all": solved_all / num_groups,
            "solved_some": 1 - (solved_none + solved_all) / num_groups,
        }

    def snapshot(self, prefix: str, *, subset: Subset, include_solve_rates: bool = True) -> MetricWindow:
        stats = self.stats()
        out = MetricWindow()
        for name in self.DISTRIBUTIONS:
            out.distribution(f"{prefix}/{name}", stats[name])
        out.distribution(f"{prefix}/shaped_reward", self.shaped_reward)
        for name in self.RATES:
            out.rate(f"{prefix}/{name}", {"mean": sum(stats[name].values)}, len(stats[name].values))
        for name, group in (("timing", self.timing), ("metrics", self.metrics), ("rewards", self.rewards)):
            for key, stat in group.stats().items():
                out.distribution(f"{prefix}/{name}/{key}", stat)
        if subset == "all":
            out.rate(f"{prefix}/has_error", {"mean": sum(self.has_error.values)}, len(self.records))
            out.rate(f"{prefix}/cancelled", {"mean": sum(self.cancelled.values)}, len(self.records))
            for key, value in self.error_types().items():
                out.count(f"{prefix}/error/{key}", float(value))
            out.rate(f"{prefix}/dropped", {"mean": sum(self.is_dropped.values)}, len(self.records))
            for reason, value in self.drop_reasons().items():
                out.count(f"{prefix}/dropped/{reason}", float(value))
            if include_solve_rates:
                num_groups = len({episode_group_id(record.episode) for record in self.records})
                out.rate(prefix, {key: value * num_groups for key, value in self.solve_rates().items()}, num_groups)
        # Truncation uses all traces; named stop conditions use only recorded conditions.
        out.rate(
            f"{prefix}/stop_condition/generation_truncated",
            {"": sum(trace.is_truncated and trace.stop_condition != "prompt_too_long" for trace in self.traces)},
            len(self.records),
        )
        conditions = [trace.stop_condition for trace in self.traces if trace.stop_condition is not None]
        out.rate(
            f"{prefix}/stop_condition",
            {condition: float(conditions.count(condition)) for condition in set(conditions)},
            len(conditions),
        )
        return out

    def to_dict(self, prefix: str, *, subset: Subset) -> dict[str, float]:
        return self.snapshot(prefix, subset=subset).to_dict()


class EpisodeMetrics:
    def __init__(
        self,
        episodes: list[EpisodeHead],
        records: list[TraceRecord],
        cancelled: set[str] | None = None,
    ) -> None:
        self.episodes = episodes
        self.records = records
        self.cancelled_ids = cancelled if cancelled is not None else set()

    def by_agent(self) -> dict[str, TraceMetrics]:
        per_agent: dict[str, list[TraceRecord]] = {}
        for record in self.records:
            per_agent.setdefault(record.trace.agent.name, []).append(record)
        return {name: TraceMetrics(records) for name, records in sorted(per_agent.items())}

    def _episode_stat(self, attr: str) -> Stat:
        by_episode = {id(episode): 0.0 for episode in self.episodes}
        for record in self.records:
            by_episode[id(record.episode)] += float(getattr(record.trace, attr))
        return Stat(list(by_episode.values()))

    @property
    def num_total_tokens(self) -> Stat:
        return self._episode_stat("num_total_tokens")

    @property
    def num_input_tokens(self) -> Stat:
        return self._episode_stat("num_input_tokens")

    @property
    def num_output_tokens(self) -> Stat:
        return self._episode_stat("num_output_tokens")

    @property
    def num_turns(self) -> Stat:
        return self._episode_stat("num_turns")

    @property
    def num_branches(self) -> Stat:
        return self._episode_stat("num_branches")

    @property
    def is_truncated(self) -> Stat:
        return Stat([float(record.trace.is_truncated) for record in self.records])

    @property
    def is_timeout(self) -> Stat:
        return Stat([float(record.trace.is_timeout) for record in self.records])

    @property
    def has_error(self) -> Stat:
        return Stat(
            [float(not episode.ok or any(trace.has_error for trace in episode.traces)) for episode in self.episodes]
        )

    @property
    def cancelled(self) -> Stat:
        """Per-episode pipeline-cancellation rate — same denominator as
        ``has_error``. Read from the id-set, not the trace records, so
        trace-less episodes still count."""
        return Stat([float(episode.id in self.cancelled_ids) for episode in self.episodes])

    def snapshot(self, *, prefix: str, subset: Subset, include_solve_rates: bool = True) -> MetricWindow:
        out = MetricWindow()
        if not self.episodes:
            return out
        metric_prefix = f"{prefix}/{subset}"
        for name in ("num_total_tokens", "num_input_tokens", "num_output_tokens", "num_turns", "num_branches"):
            out.distribution(f"{metric_prefix}/{name}", getattr(self, name))
        if subset == "all":
            out.rate(f"{metric_prefix}/has_error", {"mean": sum(self.has_error.values)}, len(self.episodes))
            out.rate(f"{metric_prefix}/cancelled", {"mean": sum(self.cancelled.values)}, len(self.episodes))
        for agent, metrics in self.by_agent().items():
            out.extend(
                metrics.snapshot(f"{metric_prefix}/{agent}", subset=subset, include_solve_rates=include_solve_rates)
            )
        return out

    def to_wandb(self, *, prefix: str, subset: Subset) -> dict[str, float]:
        return self.snapshot(prefix=prefix, subset=subset).to_dict()


class TrainMetrics(EpisodeMetrics):
    @property
    def reward(self) -> Stat:
        return Stat([float(record.trace.reward) for record in self.records])

    def snapshot(self, *, prefix: str, subset: Subset) -> MetricWindow:
        out = super().snapshot(prefix=prefix, subset=subset)
        for agent, traces in self.by_agent().items():
            metric_prefix = f"{prefix}/{subset}/{agent}"
            out.rate(
                f"{metric_prefix}/is_trainable",
                {"mean": sum(float(is_trainable(record.trace)) for record in traces.records)},
                len(traces.records),
            )
            out.rate(
                f"{metric_prefix}/is_admitted",
                {"mean": sum(float(record.admitted) for record in traces.records)},
                len(traces.records),
            )
        return out


def mean_pass_metrics(groups: Counter[tuple[int, int]]) -> dict[str, float]:
    """Each k averages only over groups large enough to contribute to it."""
    values = defaultdict(list)
    counts = Counter()
    for (attempts, correct), count in groups.items():
        for key, value in pass_metrics_from_counts(attempts, correct).items():
            # Preserve the per-group float sum without a list per group.
            values[key].append(repeat(value, count))
            counts[key] += count
    return {key: sum(chain.from_iterable(values[key])) / counts[key] for key in sorted(values)}


def pass_at_k(records: list[TraceRecord]) -> dict[str, float]:
    rewards = [record.trace.reward for record in records]
    if not set(rewards).issubset({0.0, 1.0}):
        return {}
    by_example: dict = {}
    for record in records:
        by_example.setdefault(episode_group_id(record.episode), []).append(record.trace.reward)
    return mean_pass_metrics(Counter((len(rs), rs.count(1.0)) for rs in by_example.values()))


class EvalMetrics(EpisodeMetrics):
    def __init__(self, episodes: list[EpisodeHead], records: list[TraceRecord], group_size: int) -> None:
        super().__init__(episodes, records)
        self.group_size = group_size

    @property
    def reward(self) -> Stat:
        return Stat([float(record.trace.reward) for record in self.records])

    def to_wandb(self, *, prefix: str, subset: Subset) -> dict[str, float]:
        out = super().to_wandb(prefix=prefix, subset=subset)
        for agent, traces in self.by_agent().items():
            metric_prefix = f"{prefix}/{subset}/{agent}"
            out[f"{metric_prefix}/avg@{self.group_size}"] = traces.stats()["reward"].mean()
            if subset == "effective":
                out |= {f"{metric_prefix}/{key}": value for key, value in pass_at_k(traces.records).items()}
        return out


class EpisodeCollection:
    def __init__(
        self,
        episodes: list[EpisodeHead] | None = None,
        sampled_trace_ids: set[str] | None = None,
        admitted: set[str] | None = None,
        cancelled: set[str] | None = None,
        predicate: Callable[[TraceRecord], bool] | None = None,
    ) -> None:
        self.episodes = episodes if episodes is not None else []
        self.sampled_trace_ids = sampled_trace_ids if sampled_trace_ids is not None else set()
        self.admitted = admitted if admitted is not None else {episode.id for episode in self.episodes}
        self.cancelled = cancelled if cancelled is not None else set()
        self._predicate = predicate
        self._records_cache: tuple[int, int, int, int, list[TraceRecord]] | None = None

    @property
    def records(self) -> list[TraceRecord]:
        key = (len(self.episodes), len(self.sampled_trace_ids), len(self.admitted), len(self.cancelled))
        cached = self._records_cache
        if cached is not None and cached[:4] == key:
            return cached[4]
        records = _records(self.episodes, self.sampled_trace_ids, self.admitted, self.cancelled)
        if self._predicate is not None:
            records = [record for record in records if self._predicate(record)]
        self._records_cache = (*key, records)
        return records

    @property
    def selected_episodes(self) -> list[EpisodeHead]:
        if self._predicate is None:
            return self.episodes
        selected = {id(record.episode) for record in self.records}
        return [episode for episode in self.episodes if id(episode) in selected]

    @property
    def num_traces(self) -> int:
        return len(self.records)

    @property
    def num_total_tokens(self) -> int:
        return sum(record.trace.num_total_tokens for record in self.records)

    @property
    def trimmed_episodes(self) -> list[EpisodeHead]:
        """The selected episodes, each with only its selected traces."""
        if self._predicate is None:
            return self.selected_episodes
        by_episode: dict[int, list[TraceHead]] = {}
        for record in self.records:
            by_episode.setdefault(id(record.episode), []).append(record.trace)
        return [
            episode.model_copy(update={"traces": by_episode[id(episode)]})
            for episode in self.selected_episodes
            if id(episode) in by_episode
        ]

    def append(
        self,
        episode: EpisodeHead,
        *,
        sampled_trace_ids: set[str] | None = None,
        admitted: bool = True,
        cancelled: bool = False,
    ) -> None:
        self._records_cache = None
        self.episodes.append(episode)
        self.sampled_trace_ids.update(sampled_trace_ids or set())
        if admitted:
            self.admitted.add(episode.id)
        if cancelled:
            self.cancelled.add(episode.id)

    def extend(
        self,
        episodes: list[EpisodeHead],
        *,
        sampled_trace_ids: set[str] | None = None,
        admitted: bool = True,
        cancelled: bool = False,
    ) -> None:
        self._records_cache = None
        self.episodes.extend(episodes)
        self.sampled_trace_ids.update(sampled_trace_ids or set())
        if admitted:
            self.admitted.update(episode.id for episode in episodes)
        if cancelled:
            self.cancelled.update(episode.id for episode in episodes)

    def __len__(self) -> int:
        return len(self.selected_episodes)

    def __iter__(self) -> Iterator[EpisodeHead]:
        return iter(self.selected_episodes)


class TrainEpisodes(EpisodeCollection):
    @property
    def effective(self) -> TrainEpisodes:
        return TrainEpisodes(
            self.episodes,
            self.sampled_trace_ids,
            self.admitted,
            self.cancelled,
            predicate=lambda record: (
                record.admitted
                and record.sampled
                and not record.cancelled
                and not record.trace.has_error
                and not record.trace.is_dropped
                and record.trace.agent.trainable
            ),
        )

    def by_env(self) -> dict[str, TrainEpisodes]:
        grouped: dict[str, list[EpisodeHead]] = {}
        for episode in self.selected_episodes:
            grouped.setdefault(episode_env_name(episode), []).append(episode)
        return {
            env_name: TrainEpisodes(episodes, self.sampled_trace_ids, self.admitted, self.cancelled, self._predicate)
            for env_name, episodes in grouped.items()
        }

    @property
    def metrics(self) -> TrainMetrics:
        return TrainMetrics(self.selected_episodes, self.records, self.cancelled)


@dataclass
class RolloutWindow:
    """Completed group accounting independent of whether a training batch fills."""

    metrics: MetricWindow = field(default_factory=MetricWindow)
    tokens: int = 0
    traces: int = 0
    groups: int = 0
    attempts: int = 0
    discarded: int = 0
    stale: int = 0
    errored: int = 0
    cancelled: int = 0

    def observe(
        self,
        episodes: TrainEpisodes,
        failures: list[DispatchFailure],
        cancellation: GroupCancellation | None,
        *,
        env_name: str,
        queued_trace_ids: set[str],
    ) -> None:
        cancelled = cancellation.count if cancellation is not None else 0
        attempts = len(episodes) + len(failures) + cancelled
        self.tokens += episodes.num_total_tokens
        self.traces += episodes.num_traces
        self.groups += 1
        self.attempts += attempts
        discarded = [episode for episode in episodes if not any(t.id in queued_trace_ids for t in episode.traces)]
        self.discarded += len(discarded) + len(failures) + cancelled
        if cancellation is not None:
            self.cancelled += sum(episode.id in episodes.cancelled for episode in discarded) + cancelled
        else:
            self.stale += sum(episode.id in episodes.cancelled for episode in discarded) + cancelled
        self.errored += len(failures) + sum(
            episode.id not in episodes.cancelled
            and (not episode.ok or any(trace.has_error for trace in episode.traces))
            for episode in discarded
        )
        for prefix in ("train/agg", f"train/{env_name}"):
            self.metrics.extend(episodes.metrics.snapshot(prefix=prefix, subset="all"))
            self.metrics.rate(
                f"{prefix}/all/dispatch_failure", {"mean": float(len(failures))}, len(episodes) + len(failures)
            )
            for failure in failures:
                self.metrics.count(f"{prefix}/all/dispatch_failure/{failure.error.type}", 1.0)
        self.metrics.rate("rollout/env_share", {env_name: float(episodes.num_traces)}, episodes.num_traces)
        self.metrics.count("rollout/traces/queued", float(len(queued_trace_ids)))
        self.metrics.count("rollout/traces/discarded", float(episodes.num_traces - len(queued_trace_ids)))


def _effective_eval_trace(trace: TraceHead) -> bool:
    return not trace.has_error and not trace.is_dropped and trace.agent.trainable


class EvalEpisodes(EpisodeCollection):
    def __init__(
        self,
        episodes: list[EpisodeHead],
        group_size: int,
        predicate: Callable[[TraceRecord], bool] | None = None,
    ) -> None:
        super().__init__(episodes, predicate=predicate)
        self.group_size = group_size

    @property
    def effective(self) -> EvalEpisodes:
        return EvalEpisodes(
            self.episodes, self.group_size, predicate=lambda record: _effective_eval_trace(record.trace)
        )

    @property
    def metrics(self) -> EvalMetrics:
        return EvalMetrics(self.selected_episodes, self.records, self.group_size)


@dataclass(slots=True)
class _AgentScores:
    """Finished groups with the same (attempts, successes) have identical pass metrics."""

    groups: int = 0
    solved_none: int = 0
    solved_all: int = 0
    pass_counts: Counter[tuple[int, int]] | None = field(default_factory=Counter)

    def add(self, rewards: list[tuple[float, bool]]) -> None:
        self.groups += 1
        self.solved_none += sum(r for r, _ in rewards) == 0
        self.solved_all += all(r == 1.0 for r, _ in rewards)
        if self.pass_counts is not None:
            effective = [r for r, keep in rewards if keep]
            if any(r not in (0.0, 1.0) for r in effective):
                self.pass_counts = None
            elif effective:
                self.pass_counts[len(effective), effective.count(1.0)] += 1


@dataclass(slots=True)
class _OpenEvalGroup:
    attempts: int = 0
    rewards: dict[str, list[tuple[float, bool]]] = field(default_factory=dict)

    def fold_into(self, scores: dict[str, _AgentScores]) -> None:
        for agent, rewards in self.rewards.items():
            if agent not in scores:
                scores[agent] = _AgentScores()
            scores[agent].add(rewards)


class EvalAccumulator:
    """Incremental numeric accumulator for one eval epoch.

    Folds each arriving ``EpisodeHead``, ``DispatchFailure``, or cancellation into
    numeric distributions and solve counts. Only incomplete groups keep rewards.
    """

    def __init__(self, env_name: str, group_size: int) -> None:
        self.env_name = env_name
        self.group_size = group_size
        self.prefix = f"eval/{env_name}"
        self.window = _EvalWindow()
        self.num_episodes = self.num_not_ok = self.num_failures = self.cancelled = 0
        self.failure_types: dict[str, int] = {}
        self.effective_trace_ids: list[str] = []
        self.policy_versions: set[int] = set()
        self.missing_policy = False
        self._open_groups: dict[str, _OpenEvalGroup] = {}
        self._scores: dict[str, _AgentScores] = {}
        # Running sums for console log line and prime_runs.metrics.from_episodes.
        self._eff_reward: list[float] = [0.0, 0.0]  # [sum, count]
        self._eff_truncated: list[float] = [0.0, 0.0]
        self._all_timeout: list[float] = [0.0, 0.0]
        self._prime: dict[bool, tuple[list[float], dict[str, list[float]]]] = {
            True: ([0.0, 0.0], {}),
            False: ([0.0, 0.0], {}),
        }

    @property
    def total_attempts(self) -> int:
        return self.num_episodes + self.num_failures + self.cancelled

    def _finish_attempt(self, group_id: str, group: _OpenEvalGroup) -> None:
        # Count episodes, not traces: one episode may contain several seats of the same agent.
        group.attempts += 1
        if group.attempts == self.group_size:
            self._open_groups.pop(group_id, None)
            group.fold_into(self._scores)
        else:
            self._open_groups[group_id] = group

    def add_episode(self, episode: EpisodeHead) -> None:
        self.add_episodes([episode])

    def add_episodes(self, episodes: list[EpisodeHead]) -> None:
        """Extract both metric windows once per batch of arrivals."""
        ep_all = EvalEpisodes(episodes, self.group_size)
        full = ep_all.metrics.snapshot(prefix=self.prefix, subset="all", include_solve_rates=False)
        effective = None
        if not all(ep.traces and all(_effective_eval_trace(t) for t in ep.traces) for ep in episodes):
            effective = ep_all.effective.metrics.snapshot(
                prefix=self.prefix, subset="effective", include_solve_rates=False
            )
        self.window.add_subsets(self.prefix, full, effective)

        for episode in episodes:
            self._observe_episode(episode)

    def _observe_episode(self, episode: EpisodeHead) -> None:
        self.num_episodes += 1
        self.num_not_ok += int(not episode.ok)
        span = eval_work(episode).policy
        if span is None:
            self.missing_policy = True
        else:
            self.policy_versions.add(span.start)

        if not episode.traces and episode.group is None:
            return
        group_id = episode_group_id(episode)
        group = self._open_groups.get(group_id) or _OpenEvalGroup()
        for trace in episode.traces:
            reward = float(trace.reward)
            self._all_timeout[0] += float(trace.is_timeout)
            self._all_timeout[1] += 1
            effective = _effective_eval_trace(trace)
            group.rewards.setdefault(trace.agent.name, []).append((reward, effective))
            if effective:
                self.effective_trace_ids.append(trace.id)
                self._eff_reward[0] += reward
                self._eff_reward[1] += 1
                self._eff_truncated[0] += float(trace.is_truncated)
                self._eff_truncated[1] += 1

            # Mirror prime_runs.metrics.from_episodes (trainable bucket, else all).
            merged = {k: float(r.score) for k, r in trace.rewards.items() if r is not None} | {
                k: float(v) for k, v in trace.metrics.items() if v is not None
            }
            for bucket in (False, True) if trace.agent.trainable else (False,):
                totals, metrics = self._prime[bucket]
                totals[0] += reward
                totals[1] += 1
                for k, v in merged.items():
                    pair = metrics.setdefault(k, [0.0, 0.0])
                    pair[0] += v
                    pair[1] += 1
        self._finish_attempt(group_id, group)

    def add_failure(self, failure: DispatchFailure) -> None:
        self.num_failures += 1
        self.failure_types[failure.error.type] = self.failure_types.get(failure.error.type, 0) + 1
        self.policy_versions.add(failure.policy_version)
        self._finish_attempt(failure.group_id, self._open_groups.get(failure.group_id) or _OpenEvalGroup())

    def add_cancellation(self, count: int) -> None:
        self.cancelled += count

    def summary_means(self) -> dict[str, float]:
        """Scalar means for the console log line."""
        err_counts, err_total = self.window.rates.get(f"{self.prefix}/all/has_error", ({}, 0))
        return {
            "reward": self._eff_reward[0] / self._eff_reward[1] if self._eff_reward[1] else 0.0,
            "turns": self.window.mean(f"{self.prefix}/effective/num_turns"),
            "branches": self.window.mean(f"{self.prefix}/effective/num_branches"),
            "error": err_counts.get("mean", 0.0) / err_total if err_total else 0.0,
            "truncation": self._eff_truncated[0] / self._eff_truncated[1] if self._eff_truncated[1] else 0.0,
            "timeout": self._all_timeout[0] / self._all_timeout[1] if self._all_timeout[1] else 0.0,
        }

    def to_wandb(self) -> dict[str, float]:
        out = self.window.to_dict()
        scores = self._scores
        if self._open_groups:
            # A partial or superseded epoch still reports every observed group.
            scores = deepcopy(scores)
            for group in self._open_groups.values():
                group.fold_into(scores)
        for agent, stats in sorted(scores.items()):
            prefix = f"{self.prefix}/all/{agent}"
            out[f"{prefix}/avg@{self.group_size}"] = out[f"{prefix}/reward/mean"]
            out[f"{prefix}/solved_none"] = stats.solved_none / stats.groups
            out[f"{prefix}/solved_all"] = stats.solved_all / stats.groups
            out[f"{prefix}/solved_some"] = 1.0 - (stats.solved_none + stats.solved_all) / stats.groups
            prefix = f"{self.prefix}/effective/{agent}"
            if f"{prefix}/reward/mean" not in out:
                continue
            out[f"{prefix}/avg@{self.group_size}"] = out[f"{prefix}/reward/mean"]
            if stats.pass_counts:
                for key, value in mean_pass_metrics(stats.pass_counts).items():
                    out[f"{prefix}/{key}"] = value

        if total := self.total_attempts:
            fail_prefix = f"{self.prefix}/all"
            out[f"{fail_prefix}/dispatch_failure/mean"] = self.num_failures / total
            for error_type in sorted(self.failure_types):
                out[f"{fail_prefix}/dispatch_failure/{error_type}"] = float(self.failure_types[error_type])
            if self.cancelled:
                out[f"{fail_prefix}/cancelled/count"] = float(self.cancelled)
                out[f"{fail_prefix}/cancelled/mean"] = self.cancelled / total
        return out

    def prime_summary(self) -> dict[str, Any]:
        """Run summary in the exact shape of ``prime_runs.metrics.from_episodes``."""
        totals, metrics = self._prime[True] if self._prime[True][0][1] else self._prime[False]
        return {
            "avg_reward": totals[0] / totals[1] if totals[1] else 0.0,
            "avg_metrics": {k: s / c for k, (s, c) in metrics.items()},
            "avg_error": self.num_not_ok / self.num_episodes if self.num_episodes else 0.0,
        }
