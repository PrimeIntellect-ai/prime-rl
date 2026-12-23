"""Paired online sequential checkpoint gatekeeping for evaluations.

Compares a Challenger checkpoint against a Champion baseline on paired per-task
scores matched by content hash, using finite-population without-replacement (WoR)
variance estimation:

    SE_WoR = sqrt((1 - n / N) * s_d^2 / n)

Supported stopping rules:
- ``posterior_eol``: stop when expected opportunity loss
  ``SE * (phi(z) - z * Phi(-z)) <= eol_eps``.
- ``bridge_obf``: O'Brien-Fleming boundary on Brownian-bridge information time
  ``tau(u) = u / (1 - u)`` with normalized information time
  ``t_k = tau(u_k) / tau(u_max)``.
- ``whitehead``: Whitehead Double Triangular test with Christmas-tree overshoot
  correction ``0.583 * sqrt(delta_V)`` in WoR Fisher information ``V = 1 / SE^2``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import verifiers.v1 as vf

from prime_rl.configs.components.orchestrator.sources import EvalEarlyStopConfig
from prime_rl.eval.resume import ArchivedEpisode, archives, read_records, restored_episodes
from prime_rl.monitors.file.traces import get_trace_stream
from prime_rl.monitors.file.traces.chunks import chunk_numbers
from prime_rl.utils.pathing import get_file_monitor_dir

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead

GatekeeperDecision = Literal["continue", "challenger_lost", "challenger_won", "tie"]

TIMING_PHASES = ("setup", "agent", "finalize", "scoring")
CHRISTMAS_TREE_CONSTANT = 0.583
_STD_NORMAL = NormalDist(0.0, 1.0)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


class TaskBaseline(NamedTuple):
    """Per-task Champion statistics: mean reward, rollout durations (seconds), and solve flag."""

    mean_reward: float
    durations: tuple[float, ...]
    solved: bool | None = None

    @property
    def solved_score(self) -> float:
        """Pass@k indicator: 1.0 if any rollout solved the task, else 0.0."""
        is_solved = self.solved if self.solved is not None else (self.mean_reward >= 1.0)
        return 1.0 if is_solved else 0.0


@dataclass(frozen=True)
class GatekeeperResult:
    """Outcome of a paired sequential gatekeeper check."""

    decision: GatekeeperDecision
    method: Literal["none", "posterior_eol", "bridge_obf", "whitehead"]
    delta_hat: float
    se_wor: float
    n_paired: int
    population_size: int
    diagnostic: float | tuple[float, float] | None = None
    eol: float | None = None
    z_stat: float | None = None
    boundary: float | None = None
    information_v: float | None = None
    score_s: float | None = None
    reason: str = ""


def _trace_duration(timing: Any) -> float:
    return float(sum(getattr(timing, phase).duration for phase in TIMING_PHASES))


def effective_traces(episode: EpisodeHead | vf.Episode) -> list[Any]:
    """Effective traces matching ``EvalEpisodes.effective``: non-errored, non-dropped, trainable."""
    return [trace for trace in episode.traces if not trace.has_error and not trace.is_dropped and trace.agent.trainable]


def episode_solved(episode: EpisodeHead | vf.Episode) -> bool:
    """Whether an episode contains an effective trace that solved its task.

    Respects explicit ``Trace.passed`` verdicts when provided (``True`` solves regardless
    of reward scale; ``False`` never solves), and falls back to ``reward >= 1.0`` when
    ``Trace.passed`` is ``None``.
    """
    return any(
        trace.passed is True or (trace.passed is None and float(trace.reward) >= 1.0)
        for trace in effective_traces(episode)
    )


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
        solved_by_env_step: dict[str, dict[int, dict[str, bool]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(bool))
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
            if episode_solved(episode):
                solved_by_env_step[env_name][ep_step][task_hash] = True

        out: dict[str, dict[str, TaskBaseline]] = {}
        for env_name, steps_map in rewards_by_env_step.items():
            if not steps_map:
                continue
            chosen_step = step if step is not None else max(steps_map.keys(), key=lambda s: (len(steps_map[s]), s))
            task_rewards = steps_map.get(chosen_step, {})
            task_durations = durations_by_env_step[env_name].get(chosen_step, {})
            task_solved = solved_by_env_step[env_name].get(chosen_step, {})
            out[env_name] = {
                task_hash: TaskBaseline(
                    mean_reward=sum(values) / len(values),
                    durations=tuple(task_durations[task_hash]),
                    solved=bool(task_solved.get(task_hash, False)),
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


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile on a non-empty sorted sequence."""
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


def _symmetric_cap(
    challenger_scores: Sequence[float],
    champion_scores: Sequence[float],
    quantile: float,
) -> tuple[list[float], list[float]]:
    """Apply identical lower/upper quantile capping to Champion and Challenger scores."""
    pooled = sorted((*champion_scores, *challenger_scores))
    lo = _quantile(pooled, 1.0 - quantile)
    hi = _quantile(pooled, quantile)
    return (
        [min(hi, max(lo, y)) for y in challenger_scores],
        [min(hi, max(lo, y)) for y in champion_scores],
    )


def _normal_pdf(z: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * z * z)


def _normal_upper_tail(z: float) -> float:
    """``Phi(-z) = P(Z > z)`` computed via ``erfc`` for numerical accuracy in tails."""
    return 0.5 * math.erfc(z * _INV_SQRT_2)


def _extract_champion_score(entry: float | TaskBaseline | tuple[float, Any], *, pass_at_k: bool = False) -> float:
    if isinstance(entry, TaskBaseline):
        return entry.solved_score if pass_at_k else float(entry.mean_reward)
    if isinstance(entry, tuple):
        if pass_at_k:
            if len(entry) >= 3 and entry[2] is not None:
                return 1.0 if bool(entry[2]) else 0.0
            return 1.0 if float(entry[0]) >= 1.0 else 0.0
        return float(entry[0])
    val = float(entry)
    return (1.0 if val >= 1.0 else 0.0) if pass_at_k else val


class PairedGatekeeper:
    """Sequential paired gatekeeper comparing a Challenger against a Champion baseline."""

    def __init__(
        self,
        config: EvalEarlyStopConfig,
        champion_scores: Mapping[str, float | TaskBaseline | tuple[float, Any]],
        *,
        population_size: int,
        use_pass_at_k_score: bool = False,
    ) -> None:
        self.config = config
        self.use_pass_at_k_score = use_pass_at_k_score
        self.champion_scores: dict[str, float] = {
            task_hash: _extract_champion_score(entry, pass_at_k=use_pass_at_k_score)
            for task_hash, entry in champion_scores.items()
        }
        self.population_size = max(0, int(population_size))
        self._prev_v: float = 0.0

    def _u_max(self, n_paired: int) -> float:
        """Sampling fraction ``u_max`` at the final planned interim look strictly below ``N``."""
        N = self.population_size
        step = self.config.check_every_tasks
        first_look = math.ceil(self.config.min_tasks / step) * step
        if first_look < N:
            last_look = first_look + ((N - 1 - first_look) // step) * step
        else:
            last_look = max(1, N - 1)
        n_max = min(N - 1, max(n_paired, last_look))
        return n_max / N

    def evaluate(
        self,
        challenger_scores: Mapping[str, float] | Sequence[tuple[str, float]],
    ) -> GatekeeperResult:
        """Evaluate whether to stop early given completed Challenger task scores.

        ``challenger_scores`` maps ``task_hash -> mean_reward`` (or is an ordered sequence
        of ``(task_hash, mean_reward)`` pairs). Only tasks present in the Champion baseline
        contribute to the paired differences.
        """
        cfg = self.config
        N = self.population_size

        items = challenger_scores.items() if isinstance(challenger_scores, Mapping) else challenger_scores
        chall_vals: list[float] = []
        champ_vals: list[float] = []
        for task_hash, y_chall in items:
            y_champ = self.champion_scores.get(task_hash)
            if y_champ is None:
                continue
            chall_vals.append(float(y_chall))
            champ_vals.append(y_champ)

        n = len(chall_vals)
        if n == 0:
            return GatekeeperResult(
                decision="continue",
                method=cfg.method,
                delta_hat=0.0,
                se_wor=0.0,
                n_paired=0,
                population_size=N,
                reason="no paired tasks",
            )

        if cfg.symmetric_cap_quantile is not None and n >= 2:
            chall_vals, champ_vals = _symmetric_cap(chall_vals, champ_vals, cfg.symmetric_cap_quantile)

        diffs = [y_chall - y_champ for y_chall, y_champ in zip(chall_vals, champ_vals, strict=True)]
        delta_hat = sum(diffs) / n

        if n >= 2:
            s2 = sum((d - delta_hat) ** 2 for d in diffs) / (n - 1)
            fpc = max(0.0, 1.0 - n / N) if N > 0 else 0.0
            se_wor = math.sqrt(fpc * s2 / n)
        else:
            se_wor = 0.0

        if cfg.method == "none":
            return GatekeeperResult(
                decision="continue",
                method=cfg.method,
                delta_hat=delta_hat,
                se_wor=se_wor,
                n_paired=n,
                population_size=N,
                reason="early stopping disabled",
            )

        if N < cfg.min_population_size:
            return GatekeeperResult(
                decision="continue",
                method=cfg.method,
                delta_hat=delta_hat,
                se_wor=se_wor,
                n_paired=n,
                population_size=N,
                reason=f"population size {N} < min_population_size {cfg.min_population_size}",
            )

        if n < cfg.min_tasks:
            return GatekeeperResult(
                decision="continue",
                method=cfg.method,
                delta_hat=delta_hat,
                se_wor=se_wor,
                n_paired=n,
                population_size=N,
                reason=f"paired tasks {n} < min_tasks {cfg.min_tasks}",
            )

        # Entire finite population evaluated: exact difference is known with zero sampling variance.
        if n >= N:
            decision: GatekeeperDecision = (
                "challenger_won" if delta_hat > 0.0 else ("challenger_lost" if delta_hat < 0.0 else "tie")
            )
            return GatekeeperResult(
                decision=decision,
                method=cfg.method,
                delta_hat=delta_hat,
                se_wor=0.0,
                n_paired=n,
                population_size=N,
                diagnostic=0.0 if cfg.method == "posterior_eol" else None,
                eol=0.0 if cfg.method == "posterior_eol" else None,
                reason="full population evaluated",
            )

        # Zero observed variance before exhausting N: if delta_hat is zero (e.g. an all-zero
        # prefix on a hard taskset), continue rather than stopping on degenerate variance.
        if se_wor == 0.0:
            if delta_hat == 0.0:
                return GatekeeperResult(
                    decision="continue",
                    method=cfg.method,
                    delta_hat=0.0,
                    se_wor=0.0,
                    n_paired=n,
                    population_size=N,
                    reason="zero observed variance with zero delta",
                )
            decision = "challenger_won" if delta_hat > 0.0 else "challenger_lost"
            return GatekeeperResult(
                decision=decision,
                method=cfg.method,
                delta_hat=delta_hat,
                se_wor=0.0,
                n_paired=n,
                population_size=N,
                diagnostic=0.0 if cfg.method == "posterior_eol" else None,
                eol=0.0 if cfg.method == "posterior_eol" else None,
                reason="zero observed variance with nonzero delta",
            )

        if cfg.method == "posterior_eol":
            return self._evaluate_posterior_eol(delta_hat=delta_hat, se_wor=se_wor, n_paired=n)
        if cfg.method == "bridge_obf":
            return self._evaluate_bridge_obf(delta_hat=delta_hat, se_wor=se_wor, n_paired=n)
        return self._evaluate_whitehead(delta_hat=delta_hat, se_wor=se_wor, n_paired=n)

    def _evaluate_posterior_eol(self, *, delta_hat: float, se_wor: float, n_paired: int) -> GatekeeperResult:
        z_signed = delta_hat / se_wor
        z_abs = abs(z_signed)
        eol = max(0.0, se_wor * (_normal_pdf(z_abs) - z_abs * _normal_upper_tail(z_abs)))
        if eol <= self.config.eol_eps:
            if delta_hat > 0.0:
                decision: GatekeeperDecision = "challenger_won"
            elif delta_hat < 0.0:
                decision = "challenger_lost"
            else:
                decision = "tie"
            reason = f"posterior_eol={eol:.6f} <= eol_eps={self.config.eol_eps:.6f}"
        else:
            decision = "continue"
            reason = f"posterior_eol={eol:.6f} > eol_eps={self.config.eol_eps:.6f}"
        return GatekeeperResult(
            decision=decision,
            method="posterior_eol",
            delta_hat=delta_hat,
            se_wor=se_wor,
            n_paired=n_paired,
            population_size=self.population_size,
            diagnostic=eol,
            eol=eol,
            z_stat=z_signed,
            reason=reason,
        )

    def _evaluate_bridge_obf(self, *, delta_hat: float, se_wor: float, n_paired: int) -> GatekeeperResult:
        u_k = n_paired / self.population_size
        u_max = self._u_max(n_paired)
        tau_k = u_k / (1.0 - u_k)
        tau_max = u_max / (1.0 - u_max)
        t_k = min(1.0, tau_k / tau_max)

        z_alpha_half = _STD_NORMAL.inv_cdf(1.0 - self.config.alpha / 2.0)
        boundary = z_alpha_half / math.sqrt(t_k)
        z_signed = delta_hat / se_wor

        if abs(z_signed) >= boundary:
            decision: GatekeeperDecision = "challenger_won" if z_signed > 0.0 else "challenger_lost"
            reason = f"|z|={abs(z_signed):.3f} >= bridge_obf boundary={boundary:.3f} (t={t_k:.4f})"
        else:
            decision = "continue"
            reason = f"|z|={abs(z_signed):.3f} < bridge_obf boundary={boundary:.3f} (t={t_k:.4f})"
        return GatekeeperResult(
            decision=decision,
            method="bridge_obf",
            delta_hat=delta_hat,
            se_wor=se_wor,
            n_paired=n_paired,
            population_size=self.population_size,
            diagnostic=z_signed,
            z_stat=z_signed,
            boundary=boundary,
            reason=reason,
        )

    def _evaluate_whitehead(self, *, delta_hat: float, se_wor: float, n_paired: int) -> GatekeeperResult:
        theta_r = self.config.delta_ref
        a = (2.0 / theta_r) * math.log(1.0 / self.config.alpha)
        c = theta_r / 4.0

        v_info = 1.0 / (se_wor * se_wor)
        s_score = delta_hat * v_info
        delta_v = max(0.0, v_info - self._prev_v)
        self._prev_v = max(self._prev_v, v_info)

        overshoot = CHRISTMAS_TREE_CONSTANT * math.sqrt(delta_v)
        upper_outer = a + c * v_info - overshoot
        inner_wedge = -a + 3.0 * c * v_info + overshoot

        if upper_outer <= inner_wedge:
            # Information reached or passed the triangle apex; resolve against the apex midpoint.
            apex = 0.5 * (upper_outer + inner_wedge)
            if s_score >= apex:
                decision: GatekeeperDecision = "challenger_won"
                reason = f"whitehead apex S={s_score:.2f} >= {apex:.2f} (V={v_info:.1f})"
            elif s_score <= -apex:
                decision = "challenger_lost"
                reason = f"whitehead apex S={s_score:.2f} <= -{apex:.2f} (V={v_info:.1f})"
            else:
                decision = "tie"
                reason = f"whitehead apex futility |S|={abs(s_score):.2f} < {apex:.2f} (V={v_info:.1f})"
        elif s_score >= upper_outer:
            decision = "challenger_won"
            reason = f"whitehead superiority S={s_score:.2f} >= {upper_outer:.2f} (V={v_info:.1f})"
        elif s_score <= -upper_outer:
            decision = "challenger_lost"
            reason = f"whitehead inferiority S={s_score:.2f} <= -{upper_outer:.2f} (V={v_info:.1f})"
        elif inner_wedge > 0.0 and abs(s_score) <= inner_wedge:
            decision = "tie"
            reason = f"whitehead futility |S|={abs(s_score):.2f} <= {inner_wedge:.2f} (V={v_info:.1f})"
        else:
            decision = "continue"
            reason = f"whitehead continue (V={v_info:.1f}, S={s_score:.2f}, outer={upper_outer:.2f})"

        return GatekeeperResult(
            decision=decision,
            method="whitehead",
            delta_hat=delta_hat,
            se_wor=se_wor,
            n_paired=n_paired,
            population_size=self.population_size,
            diagnostic=(v_info, s_score),
            z_stat=delta_hat / se_wor,
            information_v=v_info,
            score_s=s_score,
            reason=reason,
        )
