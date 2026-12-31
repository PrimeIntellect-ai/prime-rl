"""Online causal rollout straggler watchdog and hybrid survival-imputation scoring.

Tracks completed episode durations per environment and per rollout group strictly
causally as episodes finish. In-flight eval rollouts whose elapsed wall-clock time
exceeds ``min(sibling_cap, global_cap, hard_cap_s)`` are flagged for single-rollout
cancellation without dropping sibling rollouts in the same group.

When finalizing an evaluation epoch, rollouts capped early are imputed rather than
graded as zero: each capped rollout receives
``(sum(uncensored_sibling_rewards) + p_tail) / (n_uncensored_siblings + 1)``,
where ``p_tail`` is the mean reward of uncensored episodes whose duration is at or
above ``TAIL_QUANTILE``.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from prime_rl.configs.components.online_eval import StragglerCapConfig
    from prime_rl.env.heads import EpisodeHead
    from prime_rl.orchestrator.types import InflightEpisode

DURATION_PHASES = ("boot", "setup", "agent", "finalize", "scoring")

SIBLING_MULTIPLIER = 2.0
MIN_SIBLINGS = 1
GLOBAL_MEDIAN_MULTIPLIER = 2.5
GLOBAL_Q90_MULTIPLIER = 1.25
WARMUP_EPISODES = 12
TAIL_QUANTILE = 0.75

CapSource = Literal["sibling", "global", "hard"]


@dataclass(frozen=True, slots=True)
class CapDecision:
    """Causal threshold decision for one in-flight eval rollout."""

    threshold_s: float
    elapsed_s: float
    source: CapSource


@dataclass(frozen=True, slots=True)
class CappedRollout:
    """Metadata recorded for a single rollout cancelled by the straggler watchdog."""

    group_id: str
    task_key: str | None = None
    cap_threshold_s: float | None = None
    elapsed_s: float | None = None


def episode_duration_s(episode: EpisodeHead) -> float:
    """Wall-clock duration of an episode in seconds.

    Prefers the dispatcher-measured dispatch-to-completion wall clock when present
    (matching the in-flight watchdog clock), falling back to the wall-clock span
    across trace timing phases (or summed phase durations for synthetic fixtures).
    """
    elapsed = getattr(episode, "_elapsed_s", None)
    if elapsed is not None and elapsed > 0.0:
        return float(elapsed)
    if not episode.traces:
        return 0.0
    starts: list[float] = []
    ends: list[float] = []
    phase_sums: list[float] = []
    for trace in episode.traces:
        timing = trace.timing
        start = getattr(timing, "start", 0.0)
        if start:
            starts.append(float(start))
        phase_total = 0.0
        for phase in DURATION_PHASES:
            span = getattr(timing, phase, None)
            if span is None:
                continue
            span_start = getattr(span, "start", 0.0)
            span_end = getattr(span, "end", 0.0)
            if span_start:
                starts.append(float(span_start))
            if span_end:
                ends.append(float(span_end))
            phase_total += float(span.duration)
        phase_sums.append(phase_total)
    if starts and ends and (wall_span := max(ends) - min(starts)) > 0.0:
        return wall_span
    return max(phase_sums, default=0.0)


def sorted_quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile over a non-empty sorted sequence (``q`` in ``[0, 1]``)."""
    n = len(sorted_values)
    if n == 0:
        raise ValueError("sorted_quantile requires at least one value")
    if n == 1 or q <= 0.0:
        return float(sorted_values[0])
    if q >= 1.0:
        return float(sorted_values[-1])
    rank = q * (n - 1)
    low = int(rank)
    high = min(low + 1, n - 1)
    return float(sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (rank - low))


def compute_hybrid_reward(
    uncensored: Sequence[tuple[str | None, float, float]],
    capped: Sequence[CappedRollout],
    *,
    tail_quantile: float = TAIL_QUANTILE,
) -> float | None:
    """Compute the causal ``y_hybrid`` survival-imputed mean reward for an eval epoch.

    ``uncensored`` holds ``(group_id, duration_s, reward)`` for every uncensored
    effective episode. ``capped`` holds each ``capped_early`` rollout. Returns
    ``None`` when no uncensored effective episode exists to estimate ``p_tail``.
    """
    n_uncensored = len(uncensored)
    if n_uncensored == 0:
        return None
    if not capped:
        return sum(reward for _, _, reward in uncensored) / n_uncensored

    durations = sorted(duration for _, duration, _ in uncensored)
    q_threshold = sorted_quantile(durations, tail_quantile)
    tail_rewards = [reward for _, duration, reward in uncensored if duration >= q_threshold]
    p_tail = (
        sum(tail_rewards) / len(tail_rewards)
        if tail_rewards
        else (sum(reward for _, _, reward in uncensored) / n_uncensored)
    )

    sibling_sums: dict[str, float] = defaultdict(float)
    sibling_counts: dict[str, int] = defaultdict(int)
    for group_id, _, reward in uncensored:
        if group_id is not None:
            sibling_sums[group_id] += reward
            sibling_counts[group_id] += 1

    total_reward = sum(reward for _, _, reward in uncensored)
    for item in capped:
        n_sibs = sibling_counts.get(item.group_id, 0)
        sib_sum = sibling_sums.get(item.group_id, 0.0)
        total_reward += (sib_sum + p_tail) / (n_sibs + 1)

    return total_reward / (n_uncensored + len(capped))


class _EnvDurationState:
    """Causal completed duration and sibling reward state for one (env, step) epoch."""

    __slots__ = ("durations", "sibling_durations", "sibling_rewards")

    def __init__(self) -> None:
        self.durations: list[float] = []
        self.sibling_durations: dict[str, list[float]] = defaultdict(list)
        self.sibling_rewards: dict[str, list[float]] = defaultdict(list)


class StragglerWatchdog:
    """Online causal duration watchdog for in-flight evaluation rollouts.

    State is scoped per ``(env_name, step)`` so concurrent environments and
    successive checkpoint epochs maintain independent causal distributions.
    """

    def __init__(self, config: StragglerCapConfig) -> None:
        self.config = config
        self._state: dict[tuple[str, int], _EnvDurationState] = {}

    def _epoch_state(self, env_name: str, step: int) -> _EnvDurationState:
        key = (env_name, step)
        state = self._state.get(key)
        if state is None:
            state = _EnvDurationState()
            self._state[key] = state
        return state

    def observe(
        self,
        env_name: str,
        step: int,
        group_id: str | None,
        duration_s: float,
        reward: float | None = None,
    ) -> None:
        """Record one causally completed uncensored episode duration (and optional reward)."""
        if duration_s <= 0.0:
            return
        state = self._epoch_state(env_name, step)
        bisect.insort(state.durations, duration_s)
        if group_id is not None:
            bisect.insort(state.sibling_durations[group_id], duration_s)
            if reward is not None:
                state.sibling_rewards[group_id].append(reward)

    def observe_episode(
        self,
        episode: EpisodeHead,
        *,
        env_name: str,
        step: int,
        duration_s: float | None = None,
    ) -> None:
        """Extract causal duration and effective reward from a finished ``EpisodeHead``."""
        if not episode.ok or not episode.traces:
            return
        effective = [
            trace for trace in episode.traces if not trace.has_error and not trace.is_dropped and trace.agent.trainable
        ]
        if not effective:
            return
        measured = duration_s if duration_s is not None and duration_s > 0.0 else episode_duration_s(episode)
        if measured <= 0.0:
            return
        reward = sum(float(trace.reward) for trace in effective) / len(effective)
        group_id = episode.group.id if episode.group is not None else None
        self.observe(env_name, step, group_id, measured, reward)

    def cap_for(self, env_name: str, step: int, group_id: str) -> tuple[float, CapSource] | None:
        """Return ``(threshold_s, source)`` for an in-flight rollout, or ``None`` if no cap is active."""
        cfg = self.config
        if not cfg.enabled:
            return None

        candidates: list[tuple[float, CapSource]] = []
        state = self._state.get((env_name, step))
        if state is not None:
            siblings = state.sibling_durations.get(group_id)
            if siblings is not None and len(siblings) >= MIN_SIBLINGS:
                sib_median = sorted_quantile(siblings, 0.5)
                candidates.append((SIBLING_MULTIPLIER * sib_median, "sibling"))

            if len(state.durations) >= WARMUP_EPISODES:
                running_median = sorted_quantile(state.durations, 0.5)
                running_q90 = sorted_quantile(state.durations, 0.9)
                global_cap = max(
                    GLOBAL_MEDIAN_MULTIPLIER * running_median,
                    GLOBAL_Q90_MULTIPLIER * running_q90,
                )
                candidates.append((global_cap, "global"))

        if cfg.hard_cap_s is not None:
            candidates.append((cfg.hard_cap_s, "hard"))

        if not candidates:
            return None
        return min(candidates, key=lambda pair: pair[0])

    def check_inflight[T](
        self,
        inflight: Iterable[tuple[T, InflightEpisode]],
        *,
        step: int,
        now: float,
    ) -> list[tuple[T, InflightEpisode, CapDecision]]:
        """Return in-flight eval rollouts for ``step`` whose elapsed time exceeds their causal cap."""
        if not self.config.enabled:
            return []
        exceeded: list[tuple[T, InflightEpisode, CapDecision]] = []
        for token, meta in inflight:
            if meta.kind != "eval" or meta.step != step or meta.started_at <= 0.0 or meta.finished_at > 0.0:
                continue
            elapsed_s = now - meta.started_at
            if elapsed_s <= 0.0:
                continue
            cap = self.cap_for(meta.env_name, meta.step, str(meta.group_id))
            if cap is None:
                continue
            threshold_s, source = cap
            if elapsed_s > threshold_s:
                exceeded.append((token, meta, CapDecision(threshold_s=threshold_s, elapsed_s=elapsed_s, source=source)))
        return exceeded

    def clear_epoch(self, env_name: str, step: int) -> None:
        """Drop causal duration state for a finalized ``(env_name, step)`` epoch."""
        self._state.pop((env_name, step), None)
