"""Paired online sequential checkpoint gatekeeping for evaluations.

Compares a Challenger checkpoint against a Champion baseline on paired per-task
scores matched by content hash, using finite-population without-replacement (WoR)
variance estimation:

    SE_WoR = sqrt((1 - n / N) * s_d^2 / n)

Uses Posterior Expected Opportunity Loss (``posterior_eol``): stop when

    SE_WoR * (phi(|z|) - |z| * Phi(-|z|)) <= EOL_EPS
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import verifiers.v1 as vf

from prime_rl.eval.resume import ArchivedEpisode, archives, read_records, restored_episodes
from prime_rl.monitors.file.traces import get_trace_stream
from prime_rl.monitors.file.traces.chunks import chunk_numbers
from prime_rl.utils.pathing import get_file_monitor_dir

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead

GatekeeperDecision = Literal["continue", "challenger_lost", "challenger_won", "tie"]

EOL_EPS = 0.0002
MIN_TASKS = 32
MIN_POPULATION_SIZE = 60
CHECK_EVERY_TASKS = 32

TIMING_PHASES = ("setup", "agent", "finalize", "scoring")
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


class TaskBaseline(NamedTuple):
    """Per-task Champion statistics: mean reward and rollout durations (seconds)."""

    mean_reward: float
    durations: tuple[float, ...]


@dataclass(frozen=True)
class GatekeeperResult:
    """Outcome of a paired sequential gatekeeper check."""

    decision: GatekeeperDecision
    delta_hat: float
    se_wor: float
    n_paired: int
    population_size: int
    eol: float | None = None
    z_stat: float | None = None
    reason: str = ""


def _trace_duration(timing: Any) -> float:
    return float(sum(getattr(timing, phase).duration for phase in TIMING_PHASES))


def effective_traces(episode: EpisodeHead | vf.Episode) -> list[Any]:
    """Effective traces matching ``EvalEpisodes.effective``: non-errored, non-dropped, trainable."""
    return [trace for trace in episode.traces if not trace.has_error and not trace.is_dropped and trace.agent.trainable]


def extract_episode_score_and_duration(episode: EpisodeHead | vf.Episode) -> tuple[float, float] | None:
    """Extract the effective mean reward and total duration for a single episode.

    Matches ``EvalEpisodes.effective``: keeps only non-errored, non-dropped, trainable traces.
    Returns ``None`` when no effective traces exist.
    """
    selected = effective_traces(episode)
    if not selected:
        return None
    mean_reward = sum(float(trace.reward) for trace in selected) / len(selected)
    duration = sum(_trace_duration(trace.timing) for trace in selected)
    return mean_reward, duration


def _episode_eval_step(episode: vf.Episode) -> tuple[bool, int]:
    """Return ``(is_eval_episode, step)`` from an episode's run provenance.

    Train episodes (``vf.TrainWorkInfo``) return ``(False, 0)`` so a shared run
    directory's train rollouts never contaminate eval baselines. Unstamped episodes
    or ``vf.EvalRunInfo`` default to eval step ``0``.
    """
    run = episode.run
    if isinstance(run, vf.TrainRunInfo):
        if isinstance(run.work, vf.TrainWorkInfo):
            return False, 0
        if isinstance(run.work, vf.EvalWorkInfo):
            return True, int(run.work.step)
    return True, 0


def _resolve_stream_dirs(baseline_dir: Path) -> list[Path]:
    """Locate trace stream directories under a run dir, file-monitor dir, or direct stream dir."""
    if not baseline_dir.exists():
        raise FileNotFoundError(f"Baseline directory does not exist: {baseline_dir}")

    # Direct trace stream directory (contains chunk files directly).
    if baseline_dir.is_dir() and chunk_numbers(baseline_dir):
        return [baseline_dir]

    # Direct file-monitor directory (contains traces/stream).
    direct_stream = baseline_dir / "traces" / "stream"
    if direct_stream.is_dir():
        return [direct_stream]

    # Run directory (may have archived attempts + current file monitor directory).
    current = get_file_monitor_dir(baseline_dir)
    rel_stream = get_trace_stream(baseline_dir).relative_to(current)
    candidates = [*archives(baseline_dir), current]
    streams = [directory / rel_stream for directory in candidates if (directory / rel_stream).is_dir()]
    if streams:
        return streams

    raise FileNotFoundError(f"No trace stream found under baseline directory: {baseline_dir}")


class BaselineLoader:
    """Load Champion per-task baseline rewards and durations from a file-monitor trace stream."""

    @staticmethod
    def load_by_env(baseline_dir: Path, *, step: int | None = None) -> dict[str, dict[str, TaskBaseline]]:
        """Read ``{env_name: {task_hash: TaskBaseline}}`` from ``baseline_dir``.

        Only eval episodes are included. When a trace stream contains multiple eval
        checkpoints and ``step`` is ``None``, each environment selects a single
        checkpoint (the latest step with the largest number of evaluated tasks,
        avoiding mixing rewards across checkpoints or choosing an early-stopped partial
        epoch over a full baseline). Pass ``step`` to load one explicit checkpoint step.
        """
        streams = _resolve_stream_dirs(baseline_dir)
        seen: dict[str, set[str]] = defaultdict(set)
        archived: list[ArchivedEpisode] = []
        for stream in streams:
            for entry in read_records(stream, stream):
                env_name = entry.env.name or entry.env.id
                if entry.id not in seen[env_name]:
                    seen[env_name].add(entry.id)
                    archived.append(entry)

        rewards_by_env_step: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )
        durations_by_env_step: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )

        for episode, _ in restored_episodes(list(archived)):
            is_eval, ep_step = _episode_eval_step(episode)
            if not is_eval:
                continue
            if step is not None and ep_step != step:
                continue
            extracted = extract_episode_score_and_duration(episode)
            if extracted is None:
                continue
            reward, duration = extracted
            env_name = episode.env.name or episode.env.id
            task = episode.task
            task_hash = task.hash if task.hash is not None else vf.Task(task.data).hash
            rewards_by_env_step[env_name][ep_step][task_hash].append(reward)
            durations_by_env_step[env_name][ep_step][task_hash].append(duration)

        out: dict[str, dict[str, TaskBaseline]] = {}
        for env_name, steps_map in rewards_by_env_step.items():
            if not steps_map:
                continue
            chosen_step = step if step is not None else max(steps_map.keys(), key=lambda s: (len(steps_map[s]), s))
            task_rewards = steps_map.get(chosen_step, {})
            task_durations = durations_by_env_step[env_name].get(chosen_step, {})
            out[env_name] = {
                task_hash: TaskBaseline(
                    mean_reward=sum(values) / len(values),
                    durations=tuple(task_durations[task_hash]),
                )
                for task_hash, values in task_rewards.items()
                if values
            }
        return out

    @staticmethod
    def load(baseline_dir: Path, *, env_name: str | None = None, step: int | None = None) -> dict[str, TaskBaseline]:
        """Read ``{task_hash: TaskBaseline}`` from ``baseline_dir``.

        When ``env_name`` is given, returns only that environment's baseline (empty dict if
        absent). When ``env_name`` is ``None``, requires a single-environment baseline stream
        or returns the sole environment's baselines without pooling distinct environments.
        """
        by_env = BaselineLoader.load_by_env(baseline_dir, step=step)
        if env_name is not None:
            return by_env.get(env_name, {})
        if len(by_env) == 1:
            return next(iter(by_env.values()))
        if not by_env:
            return {}
        raise ValueError(
            f"Baseline directory {baseline_dir} contains multiple environments ({sorted(by_env)}); "
            "pass env_name to select one explicitly."
        )


def _normal_pdf(z: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * z * z)


def _normal_upper_tail(z: float) -> float:
    """``Phi(-z) = P(Z > z)`` computed via ``erfc`` for numerical accuracy in tails."""
    return 0.5 * math.erfc(z * _INV_SQRT_2)


def _extract_champion_score(entry: float | TaskBaseline | tuple[float, Any]) -> float:
    if isinstance(entry, TaskBaseline):
        return float(entry.mean_reward)
    if isinstance(entry, tuple):
        return float(entry[0])
    return float(entry)


class PairedGatekeeper:
    """Posterior EOL paired sequential gatekeeper comparing a Challenger against a Champion baseline."""

    def __init__(
        self,
        champion_scores: Mapping[str, float | TaskBaseline | tuple[float, Any]],
        *,
        population_size: int,
    ) -> None:
        self.champion_scores: dict[str, float] = {
            task_hash: _extract_champion_score(entry) for task_hash, entry in champion_scores.items()
        }
        self.population_size = max(0, int(population_size))

    def evaluate(
        self,
        challenger_scores: Mapping[str, float] | Sequence[tuple[str, float]],
    ) -> GatekeeperResult:
        """Evaluate whether to stop early given completed Challenger task scores.

        ``challenger_scores`` maps ``task_hash -> mean_reward`` (or is an ordered sequence
        of ``(task_hash, mean_reward)`` pairs). Only tasks present in the Champion baseline
        contribute to the paired differences.
        """
        N = self.population_size

        items = challenger_scores.items() if isinstance(challenger_scores, Mapping) else challenger_scores
        diffs: list[float] = []
        for task_hash, y_chall in items:
            y_champ = self.champion_scores.get(task_hash)
            if y_champ is None:
                continue
            diffs.append(float(y_chall) - y_champ)

        n = len(diffs)
        if n == 0:
            return GatekeeperResult(
                decision="continue",
                delta_hat=0.0,
                se_wor=0.0,
                n_paired=0,
                population_size=N,
                reason="no paired tasks",
            )

        delta_hat = sum(diffs) / n
        if n >= 2:
            s2 = sum((d - delta_hat) ** 2 for d in diffs) / (n - 1)
            fpc = max(0.0, 1.0 - n / N) if N > 0 else 0.0
            se_wor = math.sqrt(fpc * s2 / n)
        else:
            se_wor = 0.0

        if N < MIN_POPULATION_SIZE:
            return GatekeeperResult(
                decision="continue",
                delta_hat=delta_hat,
                se_wor=se_wor,
                n_paired=n,
                population_size=N,
                reason=f"population size {N} < min_population_size {MIN_POPULATION_SIZE}",
            )

        if n < MIN_TASKS:
            return GatekeeperResult(
                decision="continue",
                delta_hat=delta_hat,
                se_wor=se_wor,
                n_paired=n,
                population_size=N,
                reason=f"paired tasks {n} < min_tasks {MIN_TASKS}",
            )

        # Entire finite population evaluated: exact difference is known with zero sampling variance.
        if n >= N:
            decision: GatekeeperDecision = (
                "challenger_won" if delta_hat > 0.0 else ("challenger_lost" if delta_hat < 0.0 else "tie")
            )
            return GatekeeperResult(
                decision=decision,
                delta_hat=delta_hat,
                se_wor=0.0,
                n_paired=n,
                population_size=N,
                eol=0.0,
                reason="full population evaluated",
            )

        # Zero observed variance before exhausting N: if delta_hat is zero (e.g. an all-zero
        # prefix on a hard taskset), continue rather than stopping on degenerate variance.
        if se_wor == 0.0:
            if delta_hat == 0.0:
                return GatekeeperResult(
                    decision="continue",
                    delta_hat=0.0,
                    se_wor=0.0,
                    n_paired=n,
                    population_size=N,
                    reason="zero observed variance with zero delta",
                )
            decision = "challenger_won" if delta_hat > 0.0 else "challenger_lost"
            return GatekeeperResult(
                decision=decision,
                delta_hat=delta_hat,
                se_wor=0.0,
                n_paired=n,
                population_size=N,
                eol=0.0,
                reason="zero observed variance with nonzero delta",
            )

        z_signed = delta_hat / se_wor
        z_abs = abs(z_signed)
        eol = max(0.0, se_wor * (_normal_pdf(z_abs) - z_abs * _normal_upper_tail(z_abs)))
        if eol <= EOL_EPS:
            if delta_hat > 0.0:
                decision = "challenger_won"
            elif delta_hat < 0.0:
                decision = "challenger_lost"
            else:
                decision = "tie"
            reason = f"posterior_eol={eol:.6f} <= eol_eps={EOL_EPS:.6f}"
        else:
            decision = "continue"
            reason = f"posterior_eol={eol:.6f} > eol_eps={EOL_EPS:.6f}"
        return GatekeeperResult(
            decision=decision,
            delta_hat=delta_hat,
            se_wor=se_wor,
            n_paired=n,
            population_size=N,
            eol=eol,
            z_stat=z_signed,
            reason=reason,
        )
