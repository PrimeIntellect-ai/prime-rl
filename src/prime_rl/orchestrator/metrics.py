"""Episode-native train and evaluation metrics."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from prime_rl.orchestrator.algo.routing import is_trainable
from prime_rl.orchestrator.credit import trace_shaped_reward
from prime_rl.orchestrator.types import DispatchFailure, GroupCancellation
from prime_rl.orchestrator.utils import (
    compute_pass_metrics,
    episode_env_name,
    episode_group_id,
    eval_work,
    group_passed,
)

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

    def percentile(self, q: float) -> float:
        if not self.values:
            return 0.0
        values = sorted(self.values)
        rank = q / 100 * (len(values) - 1)
        low = int(rank)
        high = min(low + 1, len(values) - 1)
        return float(values[low] + (values[high] - values[low]) * (rank - low))

    def p10(self) -> float:
        return self.percentile(10)

    def p90(self) -> float:
        return self.percentile(90)

    def to_dict(self, prefix: str) -> dict[str, float]:
        if not self.values:
            return {}
        return {
            f"{prefix}/mean": self.mean(),
            f"{prefix}/max": self.max(),
            f"{prefix}/min": self.min(),
            f"{prefix}/p10": self.p10(),
            f"{prefix}/p90": self.p90(),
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
            self.distributions.setdefault(key, array("d")).extend(values)
        for key, value in other.counts.items():
            self.count(key, value)
        for prefix, (counts, total) in other.rates.items():
            self.rate(prefix, counts, total)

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

    def __init__(
        self,
        records: list[TraceRecord],
        *,
        correctness_threshold: float | None = None,
        correctness_thresholds: Mapping[str, float | None] | None = None,
    ) -> None:
        super().__init__(records)
        self.correctness_threshold = correctness_threshold
        self.correctness_thresholds = correctness_thresholds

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

    def _threshold_for(self, record: TraceRecord) -> float | None:
        if self.correctness_thresholds is None:
            return self.correctness_threshold
        return self.correctness_thresholds.get(episode_env_name(record.episode), self.correctness_threshold)

    def solve_counts(self) -> tuple[dict[str, float], int]:
        """How many groups solved none, all or some of their task, among the groups with a pass verdict
        (``group_passed``), and how many groups have one."""
        groups: dict = {}
        for record in self.records:
            groups.setdefault(episode_group_id(record.episode), []).append(record)
        return solve_counts(
            group_verdicts(
                [
                    (
                        _passed_or_threshold(
                            record.trace.passed,
                            record.trace.reward,
                            record.trace.has_error,
                            self._threshold_for(record),
                        ),
                        record.trace.reward,
                        record.trace.has_error,
                    )
                    for record in group
                ]
            )
            for group in groups.values()
        )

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
                counts, num_groups = self.solve_counts()
                if num_groups:
                    out.rate(prefix, counts, num_groups)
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
        *,
        correctness_threshold: float | None = None,
        correctness_thresholds: Mapping[str, float | None] | None = None,
    ) -> None:
        self.episodes = episodes
        self.records = records
        self.cancelled_ids = cancelled if cancelled is not None else set()
        self.correctness_threshold = correctness_threshold
        self.correctness_thresholds = correctness_thresholds

    def by_agent(self) -> dict[str, TraceMetrics]:
        per_agent: dict[str, list[TraceRecord]] = {}
        for record in self.records:
            per_agent.setdefault(record.trace.agent.name, []).append(record)
        return {
            name: TraceMetrics(
                records,
                correctness_threshold=self.correctness_threshold,
                correctness_thresholds=self.correctness_thresholds,
            )
            for name, records in sorted(per_agent.items())
        }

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


def _passed_or_threshold(
    passed: bool | None,
    reward: float,
    has_error: bool,
    correctness_threshold: float | None,
) -> bool | None:
    """Resolve a trace's pass flag before grouping: the env's ``Trace.passed`` wins, an unjudged
    errored trace stays ``None`` so ``group_verdicts`` can skip all-errored groups, and a
    configured ``correctness_threshold`` classifies an unjudged non-errored trace by reward."""
    if passed is None and not has_error and correctness_threshold is not None:
        return reward >= correctness_threshold
    return passed


def group_verdicts(entries: Sequence[tuple[bool | None, float, bool]]) -> list[bool] | None:
    """Pass verdicts for one group's traces: an errored trace the env did not judge counts as
    not passed so it does not hide its siblings' verdicts, unless every trace in the group
    errored without a verdict."""
    if all(passed is None and has_error for passed, _, has_error in entries):
        return None
    return group_passed(
        [False if passed is None and has_error else passed for passed, _, has_error in entries],
        [reward for _, reward, _ in entries],
    )


def solve_counts(groups: Iterable[list[bool] | None]) -> tuple[dict[str, float], int]:
    """Counts of groups that passed none, all or some of their rollouts, skipping groups without a
    verdict, and the number of groups counted."""
    known = [passed for passed in groups if passed is not None]
    solved_none = sum(not any(passed) for passed in known)
    solved_all = sum(all(passed) for passed in known)
    counts = {
        "solved_none": solved_none,
        "solved_all": solved_all,
        "solved_some": len(known) - solved_none - solved_all,
    }
    return counts, len(known)


def pass_at_k(records: list[TraceRecord]) -> dict[str, float]:
    by_example: dict = {}
    for record in records:
        by_example.setdefault(episode_group_id(record.episode), []).append(record.trace)
    verdicts = (
        group_verdicts([(trace.passed, trace.reward, trace.has_error) for trace in group])
        for group in by_example.values()
    )
    per_example = [compute_pass_metrics(passed) for passed in verdicts if passed is not None]
    keys = sorted({key for result in per_example for key in result})
    return {
        key: sum(result[key] for result in per_example if key in result) / sum(key in result for result in per_example)
        for key in keys
    }


class EvalMetrics(EpisodeMetrics):
    def __init__(
        self,
        episodes: list[EpisodeHead],
        records: list[TraceRecord],
        group_size: int,
        *,
        correctness_threshold: float | None = None,
    ) -> None:
        super().__init__(episodes, records, correctness_threshold=correctness_threshold)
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
        *,
        correctness_thresholds: Mapping[str, float | None] | None = None,
    ) -> None:
        self.episodes = episodes if episodes is not None else []
        self.sampled_trace_ids = sampled_trace_ids if sampled_trace_ids is not None else set()
        self.admitted = admitted if admitted is not None else {episode.id for episode in self.episodes}
        self.cancelled = cancelled if cancelled is not None else set()
        self._predicate = predicate
        self.correctness_thresholds = correctness_thresholds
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
            correctness_thresholds=self.correctness_thresholds,
        )

    def by_env(self) -> dict[str, TrainEpisodes]:
        grouped: dict[str, list[EpisodeHead]] = {}
        for episode in self.selected_episodes:
            grouped.setdefault(episode_env_name(episode), []).append(episode)
        return {
            env_name: TrainEpisodes(
                episodes,
                self.sampled_trace_ids,
                self.admitted,
                self.cancelled,
                self._predicate,
                correctness_thresholds=self.correctness_thresholds,
            )
            for env_name, episodes in grouped.items()
        }

    @property
    def metrics(self) -> TrainMetrics:
        return TrainMetrics(
            self.selected_episodes,
            self.records,
            self.cancelled,
            correctness_thresholds=self.correctness_thresholds,
        )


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


class EvalEpisodes(EpisodeCollection):
    def __init__(
        self,
        episodes: list[EpisodeHead],
        group_size: int,
        predicate: Callable[[TraceRecord], bool] | None = None,
        *,
        correctness_threshold: float | None = None,
    ) -> None:
        super().__init__(episodes, predicate=predicate)
        self.group_size = group_size
        self.correctness_threshold = correctness_threshold

    @property
    def effective(self) -> EvalEpisodes:
        return EvalEpisodes(
            self.episodes,
            self.group_size,
            predicate=lambda record: (
                not record.trace.has_error and not record.trace.is_dropped and record.trace.agent.trainable
            ),
            correctness_threshold=self.correctness_threshold,
        )

    @property
    def metrics(self) -> EvalMetrics:
        return EvalMetrics(
            self.selected_episodes,
            self.records,
            self.group_size,
            correctness_threshold=self.correctness_threshold,
        )


class EvalAccumulator:
    """Incremental numeric accumulator for one eval epoch.

    Folds each arriving ``EpisodeHead``, ``DispatchFailure``, or cancellation into
    ``MetricWindow`` (compact ``array('d')`` distributions) + per-group reward lists,
    immediately dropping the head instead of retaining all episodes across the epoch.
    """

    def __init__(
        self,
        env_name: str,
        group_size: int,
        *,
        correctness_threshold: float | None = None,
    ) -> None:
        self.env_name = env_name
        self.group_size = group_size
        self.correctness_threshold = correctness_threshold
        self.prefix = f"eval/{env_name}"
        self.window = MetricWindow()
        self.num_episodes = self.num_not_ok = self.num_failures = self.cancelled = 0
        self.failure_types: dict[str, int] = {}
        self.effective_trace_ids: list[str] = []
        self.policy_versions: set[int] = set()
        self.missing_policy = False
        # agent -> group id -> (passed, reward, has_error) / (passed, reward) of each trace
        self._all_groups: dict[str, dict[str, list[tuple[bool | None, float, bool]]]] = {}
        self._eff_groups: dict[str, dict[str, list[tuple[bool | None, float]]]] = {}
        self._agents_all: set[str] = set()
        self._agents_eff: set[str] = set()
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

    def add_episode(self, episode: EpisodeHead) -> None:
        self.num_episodes += 1
        self.num_not_ok += int(not episode.ok)
        span = eval_work(episode).policy
        if span is None:
            self.missing_policy = True
        else:
            self.policy_versions.add(span.start)

        ep_all = EvalEpisodes([episode], self.group_size, correctness_threshold=self.correctness_threshold)
        ep_eff = ep_all.effective
        self.window.extend(ep_all.metrics.snapshot(prefix=self.prefix, subset="all", include_solve_rates=False))
        self.window.extend(ep_eff.metrics.snapshot(prefix=self.prefix, subset="effective", include_solve_rates=False))

        group_id = episode_group_id(episode) if episode.traces else None
        for trace in episode.traces:
            reward = float(trace.reward)
            self._agents_all.add(trace.agent.name)
            self._all_timeout[0] += float(trace.is_timeout)
            self._all_timeout[1] += 1
            if group_id is not None:
                self._all_groups.setdefault(trace.agent.name, {}).setdefault(group_id, []).append(
                    (
                        _passed_or_threshold(trace.passed, reward, trace.has_error, self.correctness_threshold),
                        reward,
                        trace.has_error,
                    )
                )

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

        for record in ep_eff.records:
            trace = record.trace
            reward = float(trace.reward)
            agent = trace.agent.name
            self._agents_eff.add(agent)
            self.effective_trace_ids.append(trace.id)
            self._eff_reward[0] += reward
            self._eff_reward[1] += 1
            self._eff_truncated[0] += float(trace.is_truncated)
            self._eff_truncated[1] += 1
            if group_id is not None:
                self._eff_groups.setdefault(agent, {}).setdefault(group_id, []).append((trace.passed, reward))

    def add_failure(self, failure: DispatchFailure) -> None:
        self.num_failures += 1
        self.failure_types[failure.error.type] = self.failure_types.get(failure.error.type, 0) + 1
        self.policy_versions.add(failure.policy_version)

    def add_cancellation(self, count: int) -> None:
        self.cancelled += count

    def summary_means(self) -> dict[str, float]:
        """Scalar means for the console log line."""
        dist = self.window.distributions
        err_counts, err_total = self.window.rates.get(f"{self.prefix}/all/has_error", ({}, 0))
        return {
            "reward": self._eff_reward[0] / self._eff_reward[1] if self._eff_reward[1] else 0.0,
            "turns": Stat(dist.get(f"{self.prefix}/effective/num_turns", ())).mean(),
            "branches": Stat(dist.get(f"{self.prefix}/effective/num_branches", ())).mean(),
            "error": err_counts.get("mean", 0.0) / err_total if err_total else 0.0,
            "truncation": self._eff_truncated[0] / self._eff_truncated[1] if self._eff_truncated[1] else 0.0,
            "timeout": self._all_timeout[0] / self._all_timeout[1] if self._all_timeout[1] else 0.0,
        }

    def to_wandb(self) -> dict[str, float]:
        out = self.window.to_dict()
        for agent in sorted(self._agents_all):
            prefix = f"{self.prefix}/all/{agent}"
            out[f"{prefix}/avg@{self.group_size}"] = Stat(self.window.distributions.get(f"{prefix}/reward", ())).mean()
            counts, num_groups = solve_counts(
                group_verdicts(entries) for entries in self._all_groups.get(agent, {}).values()
            )
            if num_groups:
                for key, count in counts.items():
                    out[f"{prefix}/{key}"] = count / num_groups

        for agent in sorted(self._agents_eff):
            prefix = f"{self.prefix}/effective/{agent}"
            out[f"{prefix}/avg@{self.group_size}"] = Stat(self.window.distributions.get(f"{prefix}/reward", ())).mean()
            verdicts = (group_passed(*zip(*pairs, strict=True)) for pairs in self._eff_groups.get(agent, {}).values())
            if per_example := [compute_pass_metrics(passed) for passed in verdicts if passed is not None]:
                for key in sorted({k for r in per_example for k in r}):
                    out[f"{prefix}/{key}"] = sum(r[key] for r in per_example if key in r) / sum(
                        key in r for r in per_example
                    )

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
