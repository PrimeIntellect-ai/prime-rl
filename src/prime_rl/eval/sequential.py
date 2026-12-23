"""Pure-Python statistical primitives for fast evaluation estimation and sequential gatekeeping.

Provides deterministic and low-discrepancy task orderings, causal straggler capping with
tail-shrunk survival imputation, finite-population without-replacement sequential stopping
rules, and single-wave cost-aware subsampling with bounded confidence intervals.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist
from typing import Literal

_STD_NORMAL = NormalDist(0.0, 1.0)
_TWO_PI_SQRT = math.sqrt(2.0 * math.pi)
# Siegmund (1985) Brownian overshoot constant: -zeta(1/2) / sqrt(2 * pi) ~= 0.5826.
_WHITEHEAD_OVERSHOOT = 0.583

StopStatus = Literal["continue", "win", "lose", "tie"]

__all__ = [
    "StopDecision",
    "StopStatus",
    "bridge_obf_decision",
    "causal_straggler_threshold",
    "cf_pai_estimate",
    "cf_pai_weights",
    "dalenius_hodges_cost_neyman",
    "hash_shuffle_order",
    "owen_1d_rqmc_order",
    "posterior_eol_decision",
    "pseudo_el_ci",
    "stratified_mean_and_se",
    "whitehead_triangular_decision",
    "wor_se",
    "y_hybrid_impute",
]


@dataclass(frozen=True)
class StopDecision:
    """Result of a sequential stopping rule evaluated on paired task differences."""

    stop: bool
    status: StopStatus
    n: int
    mean: float
    se: float
    z: float
    statistic: float
    boundary: float


def _quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated empirical quantile matching NumPy's default ``linear`` method."""
    if not values:
        raise ValueError("values must be non-empty")
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"quantile must be in [0, 1], got {q}")
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return float(ordered[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _sample_mean_and_var(values: Sequence[float]) -> tuple[float, float]:
    """Return ``(mean, sample_variance)`` with Bessel's correction (``ddof=1``)."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = math.fsum(values) / n
    if n < 2:
        return mean, 0.0
    ss = math.fsum((x - mean) ** 2 for x in values)
    return mean, ss / (n - 1)


def _validate_population(n: int, population_size: int) -> None:
    if population_size <= 0:
        raise ValueError(f"population_size must be positive, got {population_size}")
    if n > population_size:
        raise ValueError(f"sample size {n} exceeds population_size {population_size}")


# ---------------------------------------------------------------------------
# 1. Task ordering
# ---------------------------------------------------------------------------


def hash_shuffle_order(task_hashes: Sequence[str], seed: int) -> list[int]:
    """Return deterministic permutation indices sorted by keyed ``blake2b(f"{seed}:{h}")``.

    Because each key depends only on ``(seed, task_hash)``, the relative order of any
    subset of tasks is invariant to additions or removals elsewhere in the benchmark.
    """
    keyed = [
        (
            hashlib.blake2b(f"{seed}:{task_hash}".encode(), digest_size=16).digest(),
            idx,
        )
        for idx, task_hash in enumerate(task_hashes)
    ]
    keyed.sort(key=lambda pair: (pair[0], pair[1]))
    return [idx for _, idx in keyed]


def owen_1d_rqmc_order(scores: Sequence[float], seed: int) -> list[int]:
    """Return a 1D randomized dyadic (Owen-scrambled) task ordering on auxiliary scores.

    Sorts tasks by ``scores`` with deterministic seeded tie-breaking, then recursively
    splits the sorted sequence into halves, randomly flips left/right per internal node,
    and interleaves the two halves. Every prefix therefore balances tasks evenly across
    difficulty strata while remaining an unbiased randomized permutation in expectation.
    """
    n = len(scores)
    if n <= 1:
        return list(range(n))

    rng = random.Random(seed)
    tie_breakers = [rng.random() for _ in range(n)]
    sorted_indices = sorted(range(n), key=lambda i: (float(scores[i]), tie_breakers[i]))

    def _scramble(block: list[int]) -> list[int]:
        m = len(block)
        if m <= 1:
            return block
        mid = m // 2
        left = _scramble(block[:mid])
        right = _scramble(block[mid:])
        if rng.getrandbits(1):
            left, right = right, left
        out: list[int] = []
        max_len = max(len(left), len(right))
        for i in range(max_len):
            if i < len(left):
                out.append(left[i])
            if i < len(right):
                out.append(right[i])
        return out

    return _scramble(sorted_indices)


# ---------------------------------------------------------------------------
# 2. Rollout straggler capping & causal survival imputation
# ---------------------------------------------------------------------------


def causal_straggler_threshold(
    finished_durations: Sequence[float],
    sibling_durations: Sequence[float] = (),
    *,
    sib_multiplier: float = 2.0,
    min_siblings: int = 1,
    global_median_multiplier: float = 2.5,
    global_q90_multiplier: float = 1.25,
    warmup: int = 12,
    hard_cap_s: float | None = None,
) -> float | None:
    """Compute a causal elapsed-time straggler cap using only already-finished rollouts.

    Combines an optional per-task sibling cap (``sib_multiplier * median(siblings)`` once
    at least ``min_siblings`` siblings have finished), a global duration cap
    (``max(global_median_multiplier * median, global_q90_multiplier * q90)`` once at least
    ``warmup`` rollouts have finished), and an optional ``hard_cap_s``, returning the
    tightest active cap or ``None`` if no cap is active yet.
    """
    candidates: list[float] = []

    if len(sibling_durations) >= min_siblings and min_siblings > 0:
        sib_med = _quantile(sibling_durations, 0.5)
        if sib_med > 0.0:
            candidates.append(sib_multiplier * sib_med)

    if len(finished_durations) >= warmup and warmup > 0:
        g_med = _quantile(finished_durations, 0.5)
        g_q90 = _quantile(finished_durations, 0.9)
        global_cap = max(global_median_multiplier * g_med, global_q90_multiplier * g_q90)
        if global_cap > 0.0:
            candidates.append(global_cap)

    if hard_cap_s is not None:
        if hard_cap_s <= 0.0:
            raise ValueError(f"hard_cap_s must be positive, got {hard_cap_s}")
        candidates.append(float(hard_cap_s))

    return min(candidates) if candidates else None


def y_hybrid_impute(
    rewards: Sequence[float | None],
    durations: Sequence[float],
    task_keys: Sequence[str],
    censored: Sequence[bool],
    *,
    tail_quantile: float = 0.75,
    prior_weight: float = 1.0,
) -> list[float]:
    """Impute right-censored rollouts via tail-shrunk same-task sibling pooling.

    Uncensored rollouts keep their observed rewards. For each censored rollout, its
    imputed reward shrinks the empirical mean of uncensored rollouts on the same task
    toward the empirical pass rate of uncensored rollouts in the slowest duration tail
    (``duration >= quantile(tail_quantile)``):

        y_hat = (sum_{s in S_i} y_s + prior_weight * p_tail) / (|S_i| + prior_weight)

    When a task has no uncensored siblings, ``y_hat`` falls back to ``p_tail`` rather than
    zero.
    """
    n = len(rewards)
    if not (len(durations) == n and len(task_keys) == n and len(censored) == n):
        raise ValueError("rewards, durations, task_keys, and censored must have the same length")
    if not (0.0 <= tail_quantile <= 1.0):
        raise ValueError(f"tail_quantile must be in [0, 1], got {tail_quantile}")
    if prior_weight < 0.0:
        raise ValueError(f"prior_weight must be non-negative, got {prior_weight}")
    if n == 0:
        return []

    uncensored_indices: list[int] = []
    uncensored_durations: list[float] = []
    sibling_rewards: dict[str, list[float]] = defaultdict(list)

    for i in range(n):
        if not censored[i]:
            val = rewards[i]
            if val is None:
                raise ValueError(f"uncensored rollout at index {i} has None reward")
            fval = float(val)
            uncensored_indices.append(i)
            uncensored_durations.append(float(durations[i]))
            sibling_rewards[task_keys[i]].append(fval)

    if uncensored_indices:
        cutoff = _quantile(uncensored_durations, tail_quantile)
        tail_vals = [float(rewards[i]) for i in uncensored_indices if durations[i] >= cutoff]  # type: ignore[arg-type]
        p_tail = math.fsum(tail_vals) / len(tail_vals)
    else:
        p_tail = 0.0

    imputed: list[float] = []
    for i in range(n):
        if not censored[i]:
            imputed.append(float(rewards[i]))  # type: ignore[arg-type]
            continue
        sibs = sibling_rewards.get(task_keys[i])
        if sibs:
            denom = len(sibs) + prior_weight
            imputed.append((math.fsum(sibs) + prior_weight * p_tail) / denom)
        else:
            imputed.append(p_tail)
    return imputed


# ---------------------------------------------------------------------------
# 3. Finite-population without-replacement sequential stopping
# ---------------------------------------------------------------------------


def wor_se(diffs: Sequence[float], population_size: int) -> float:
    """Finite-population without-replacement standard error of the sample mean.

    Computes ``sqrt(max(0, 1 - n / N) * s^2 / n)`` where ``s^2`` is the unbiased sample
    variance (``ddof=1``). Returns ``0.0`` when ``n == population_size`` (full census)
    and ``inf`` when ``n < 2`` and ``n < population_size``.
    """
    n = len(diffs)
    _validate_population(n, population_size)
    if n == population_size:
        return 0.0
    if n < 2:
        return math.inf
    _, var = _sample_mean_and_var(diffs)
    fpc = max(0.0, 1.0 - n / population_size)
    return math.sqrt(fpc * var / n)


def _direction_status(mean: float) -> StopStatus:
    if mean > 0.0:
        return "win"
    if mean < 0.0:
        return "lose"
    return "tie"


def posterior_eol_decision(
    diffs: Sequence[float],
    population_size: int,
    *,
    eps: float = 0.0005,
    min_tasks: int = 32,
) -> StopDecision:
    """Bayesian Expected Opportunity Loss (EOL) stopping rule under a flat Normal prior.

    Given paired differences ``d_i = y_B,i - y_A,i``, the posterior over the finite
    population mean difference is approximated as ``Normal(mean, SE_WoR^2)``. The expected
    opportunity loss of choosing the currently leading arm is:

        EOL = SE_WoR * (phi(|z|) - |z| * Phi(-|z|)),   z = mean / SE_WoR

    Stops once ``n >= min_tasks`` (or the full population is observed) and ``EOL <= eps``.
    """
    n = len(diffs)
    _validate_population(n, population_size)
    if eps < 0.0:
        raise ValueError(f"eps must be non-negative, got {eps}")

    mean, _ = _sample_mean_and_var(diffs)
    se = wor_se(diffs, population_size)

    if n == population_size:
        return StopDecision(
            stop=True,
            status=_direction_status(mean),
            n=n,
            mean=mean,
            se=0.0,
            z=math.copysign(math.inf, mean) if mean != 0.0 else 0.0,
            statistic=0.0,
            boundary=eps,
        )

    if n < max(2, min_tasks):
        z = mean / se if (se > 0.0 and math.isfinite(se)) else 0.0
        return StopDecision(
            stop=False,
            status="continue",
            n=n,
            mean=mean,
            se=se,
            z=z,
            statistic=math.inf,
            boundary=eps,
        )

    if se == 0.0:
        z = math.copysign(math.inf, mean) if mean != 0.0 else 0.0
        return StopDecision(
            stop=True,
            status=_direction_status(mean),
            n=n,
            mean=mean,
            se=0.0,
            z=z,
            statistic=0.0,
            boundary=eps,
        )

    z = mean / se
    abs_z = abs(z)
    phi = math.exp(-0.5 * abs_z * abs_z) / _TWO_PI_SQRT
    tail_cdf = _STD_NORMAL.cdf(-abs_z)
    eol = max(0.0, se * (phi - abs_z * tail_cdf))

    if eol <= eps:
        return StopDecision(
            stop=True,
            status=_direction_status(mean),
            n=n,
            mean=mean,
            se=se,
            z=z,
            statistic=eol,
            boundary=eps,
        )
    return StopDecision(
        stop=False,
        status="continue",
        n=n,
        mean=mean,
        se=se,
        z=z,
        statistic=eol,
        boundary=eps,
    )


def _obf_exit_probability(info_fractions: Sequence[float], c_obf: float) -> float:
    """Two-sided type-I error of an OBF boundary ``|Z_k| >= c_obf / sqrt(t_k)`` via Armitage-McPherson quadrature."""
    # Standardized Brownian motion B(t) at times t_k has Z_k = B(t_k) / sqrt(t_k),
    # so |Z_k| < c_obf / sqrt(t_k) iff |B(t_k)| < c_obf for every k.
    if not info_fractions:
        return 0.0
    if c_obf <= 0.0:
        return 1.0

    # Early looks with c / sqrt(t) > 8.5 have exit probability < 2e-17 and can be skipped
    # without aliasing the narrow initial Gaussian peak on the quadrature grid.
    active = [t for t in info_fractions if t > 0.0 and c_obf / math.sqrt(t) <= 8.5]
    if not active:
        return 0.0
    if len(active) == 1:
        return 2.0 * _STD_NORMAL.cdf(-c_obf / math.sqrt(active[0]))

    def _simpson_grid(bound: float, num_points: int) -> tuple[list[float], list[float]]:
        h = (2.0 * bound) / (num_points - 1)
        xs = [-bound + i * h for i in range(num_points)]
        ws = [
            (h / 3.0) * (1.0 if (i == 0 or i == num_points - 1) else (4.0 if i % 2 == 1 else 2.0))
            for i in range(num_points)
        ]
        return xs, ws

    t0 = active[0]
    sd0 = math.sqrt(t0)
    bound0 = min(c_obf, 8.5 * sd0)
    m0 = max(65, min(201, int(math.ceil(2.0 * bound0 / (0.25 * sd0))) | 1))
    xs, ws = _simpson_grid(bound0, m0)
    inv_sd0 = 1.0 / sd0
    density = [math.exp(-0.5 * (x * inv_sd0) ** 2) / (_TWO_PI_SQRT * sd0) for x in xs]

    for k in range(1, len(active) - 1):
        dt = active[k] - active[k - 1]
        if dt <= 0.0:
            continue
        sd = math.sqrt(dt)
        bound_k = min(c_obf, 8.5 * math.sqrt(active[k]))
        mk = max(65, min(201, int(math.ceil(2.0 * bound_k / (0.25 * sd))) | 1))
        next_xs, next_ws = _simpson_grid(bound_k, mk)
        weighted = [density[j] * ws[j] for j in range(len(xs))]
        inv_2dt = 0.5 / dt
        norm_const = 1.0 / (_TWO_PI_SQRT * sd)
        next_density = [
            norm_const * math.fsum(weighted[j] * math.exp(-((nx - xs[j]) ** 2) * inv_2dt) for j in range(len(xs)))
            for nx in next_xs
        ]
        xs, ws, density = next_xs, next_ws, next_density

    # Exact analytic survival probability for the final transition to active[-1].
    dt_last = active[-1] - active[-2]
    if dt_last <= 0.0:
        surviving = math.fsum(density[j] * ws[j] for j in range(len(xs)))
    else:
        inv_sd_last = 1.0 / math.sqrt(dt_last)
        surviving = math.fsum(
            density[j]
            * ws[j]
            * (_STD_NORMAL.cdf((c_obf - xs[j]) * inv_sd_last) - _STD_NORMAL.cdf((-c_obf - xs[j]) * inv_sd_last))
            for j in range(len(xs))
        )
    return min(1.0, max(0.0, 1.0 - surviving))


@lru_cache(maxsize=256)
def _solve_obf_constant(info_fractions: tuple[float, ...], alpha: float) -> float:
    """Solve for ``c_obf`` such that ``P(exists k: |Z_k| >= c_obf / sqrt(t_k)) = alpha``."""
    z_base = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    if len(info_fractions) <= 1:
        return z_base * math.sqrt(info_fractions[0]) if info_fractions else z_base

    lo = z_base * 0.5
    hi = z_base * 2.5
    while _obf_exit_probability(info_fractions, hi) > alpha:
        hi *= 1.5
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if _obf_exit_probability(info_fractions, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bridge_obf_decision(
    diffs: Sequence[float],
    population_size: int,
    look_sizes: Sequence[int],
    *,
    alpha: float = 0.05,
) -> StopDecision:
    """O'Brien-Fleming group-sequential test on Brownian-bridge without-replacement time.

    Under without-replacement sampling from a finite population of size ``N``, the
    standardized partial-sum process maps to standard Brownian motion under the
    time change ``tau(u) = u / (1 - u)`` where ``u = n / N``. Normalizing by the final
    pre-census look ``u_max`` gives information fractions ``t_k = tau(u_k) / tau(u_max)``
    in ``(0, 1]`` and O'Brien-Fleming boundaries ``|z| >= c_obf / sqrt(t_k)``.

    The critical constant ``c_obf`` is calibrated numerically for the given ``look_sizes``
    schedule so overall two-sided type-I error equals ``alpha``.
    """
    n = len(diffs)
    _validate_population(n, population_size)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not look_sizes:
        raise ValueError("look_sizes must be non-empty")

    cleaned_looks = sorted(set(look_sizes))
    if cleaned_looks[0] <= 0 or cleaned_looks[-1] > population_size:
        raise ValueError(f"look_sizes must lie in [1, {population_size}]")

    mean, _ = _sample_mean_and_var(diffs)
    se = wor_se(diffs, population_size)

    if n == population_size:
        z = math.copysign(math.inf, mean) if mean != 0.0 else 0.0
        return StopDecision(
            stop=True,
            status=_direction_status(mean),
            n=n,
            mean=mean,
            se=0.0,
            z=z,
            statistic=abs(z),
            boundary=0.0,
        )

    # Information time tau(u) = u / (1 - u) is finite for u < 1.
    # For a schedule ending at the full census N, anchor tau_max at the last interior look
    # (or 1 - 1 / (2N) if N is the only look) so all interior looks have finite fractions.
    interior_looks = [k for k in cleaned_looks if k < population_size]
    if not interior_looks:
        u_cur = n / population_size
        t_cur = (u_cur / (1.0 - u_cur)) / ((1.0 - 0.5 / population_size) / (0.5 / population_size))
        c_obf = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    else:
        u_max = interior_looks[-1] / population_size
        tau_max = u_max / (1.0 - u_max)
        info_fractions = tuple((k / population_size) / (1.0 - k / population_size) / tau_max for k in interior_looks)
        c_obf = _solve_obf_constant(info_fractions, alpha)
        u_cur = n / population_size
        t_cur = (u_cur / (1.0 - u_cur)) / tau_max

    boundary = c_obf / math.sqrt(t_cur) if t_cur > 0.0 else math.inf

    if n < 2 or not math.isfinite(se):
        return StopDecision(
            stop=False,
            status="continue",
            n=n,
            mean=mean,
            se=se,
            z=0.0,
            statistic=0.0,
            boundary=boundary,
        )

    if se == 0.0:
        z = math.copysign(math.inf, mean) if mean != 0.0 else 0.0
        stop = mean != 0.0
        return StopDecision(
            stop=stop,
            status=_direction_status(mean) if stop else "continue",
            n=n,
            mean=mean,
            se=0.0,
            z=z,
            statistic=abs(z),
            boundary=boundary,
        )

    z = mean / se
    abs_z = abs(z)
    if abs_z >= boundary:
        return StopDecision(
            stop=True,
            status=_direction_status(mean),
            n=n,
            mean=mean,
            se=se,
            z=z,
            statistic=abs_z,
            boundary=boundary,
        )
    return StopDecision(
        stop=False,
        status="continue",
        n=n,
        mean=mean,
        se=se,
        z=z,
        statistic=abs_z,
        boundary=boundary,
    )


def whitehead_triangular_decision(
    diffs: Sequence[float],
    population_size: int,
    *,
    alpha: float = 0.05,
    delta_ref: float = 0.04,
    prev_info: float = 0.0,
    min_tasks: int = 32,
) -> StopDecision:
    """Whitehead (1997) Double Triangular sequential test in WoR Fisher information.

    Tracks score ``Z = mean / SE_WoR^2`` against without-replacement Fisher information
    ``V = 1 / SE_WoR^2`` with reference effect size ``delta_ref`` and two-sided error
    ``alpha`` (power ``1 - alpha / 2`` at ``+-delta_ref``).

    For each look, the continuous-time triangular boundaries are adjusted inward by the
    Christmas-tree overshoot correction ``0.583 * sqrt(max(0, V - prev_info))``:

    - Outer superiority boundary: ``a + (delta_ref / 4) * V - 0.583 * sqrt(delta_V)``
    - Inner futility wedge: ``-a + (3 * delta_ref / 4) * V + 0.583 * sqrt(delta_V)``

    where ``a = (2 / delta_ref) * log(1 / alpha)`` (one-sided ``alpha / 2`` per arm:
    ``2 * alpha_1 = alpha``). Crossing the outer boundary stops with ``"win"`` or
    ``"lose"``; entering the inner wedge (``|Z| <= inner_boundary`` once ``inner_boundary >= 0``)
    stops for futility with ``"tie"``.
    """
    n = len(diffs)
    _validate_population(n, population_size)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if delta_ref <= 0.0:
        raise ValueError(f"delta_ref must be positive, got {delta_ref}")
    if prev_info < 0.0:
        raise ValueError(f"prev_info must be non-negative, got {prev_info}")

    mean, _ = _sample_mean_and_var(diffs)
    se = wor_se(diffs, population_size)

    # Whitehead (1997) symmetric double triangular test:
    # Each one-sided arm uses alpha_1 = alpha / 2, giving a = (2 / delta_ref) * ln(1 / (2 * alpha_1)).
    a = (2.0 / delta_ref) * math.log(1.0 / alpha)

    if n == population_size:
        z = math.copysign(math.inf, mean) if mean != 0.0 else 0.0
        return StopDecision(
            stop=True,
            status=_direction_status(mean),
            n=n,
            mean=mean,
            se=0.0,
            z=z,
            statistic=abs(z),
            boundary=a,
        )

    if n < max(2, min_tasks):
        z = mean / se if (se > 0.0 and math.isfinite(se)) else 0.0
        return StopDecision(
            stop=False,
            status="continue",
            n=n,
            mean=mean,
            se=se,
            z=z,
            statistic=0.0,
            boundary=a,
        )

    if se == 0.0:
        z = math.copysign(math.inf, mean) if mean != 0.0 else 0.0
        return StopDecision(
            stop=True,
            status=_direction_status(mean),
            n=n,
            mean=mean,
            se=0.0,
            z=z,
            statistic=math.inf if mean != 0.0 else 0.0,
            boundary=a,
        )

    v = 1.0 / (se * se)
    score = mean * v  # Z_score = mean / SE^2
    abs_score = abs(score)
    z = mean / se

    delta_v = max(0.0, v - prev_info)
    overshoot = _WHITEHEAD_OVERSHOOT * math.sqrt(delta_v)

    outer_boundary = a + 0.25 * delta_ref * v - overshoot
    inner_boundary = -a + 0.75 * delta_ref * v + overshoot

    # Once the adjusted boundaries meet or cross (at or past the apex), decide immediately
    # using the likelihood-ratio midpoint (outer + inner) / 2 = 0.5 * delta_ref * V.
    if outer_boundary <= inner_boundary:
        apex_boundary = 0.5 * delta_ref * v
        if abs_score >= apex_boundary and mean != 0.0:
            return StopDecision(
                stop=True,
                status=_direction_status(mean),
                n=n,
                mean=mean,
                se=se,
                z=z,
                statistic=abs_score,
                boundary=apex_boundary,
            )
        return StopDecision(
            stop=True,
            status="tie",
            n=n,
            mean=mean,
            se=se,
            z=z,
            statistic=abs_score,
            boundary=apex_boundary,
        )

    if abs_score >= outer_boundary:
        return StopDecision(
            stop=True,
            status=_direction_status(mean),
            n=n,
            mean=mean,
            se=se,
            z=z,
            statistic=abs_score,
            boundary=outer_boundary,
        )

    if inner_boundary >= 0.0 and abs_score <= inner_boundary:
        return StopDecision(
            stop=True,
            status="tie",
            n=n,
            mean=mean,
            se=se,
            z=z,
            statistic=abs_score,
            boundary=inner_boundary,
        )

    return StopDecision(
        stop=False,
        status="continue",
        n=n,
        mean=mean,
        se=se,
        z=z,
        statistic=abs_score,
        boundary=outer_boundary,
    )


# ---------------------------------------------------------------------------
# 4. Single-run subsampling & bounded confidence intervals
# ---------------------------------------------------------------------------


def _dalenius_hodges_strata(
    task_scores: Sequence[float],
    num_strata: int,
) -> list[list[int]]:
    """Partition task indices into ``num_strata`` groups via the cumulative ``sqrt(f)`` rule."""
    n = len(task_scores)
    if n == 0:
        return []
    k = min(num_strata, n)
    if k <= 1:
        return [list(range(n))]

    min_s = min(task_scores)
    max_s = max(task_scores)
    if max_s <= min_s:
        # Degenerate constant scores: fall back to balanced contiguous strata.
        ordered = list(range(n))
        return [ordered[(i * n) // k : ((i + 1) * n) // k] for i in range(k)]

    num_bins = min(max(k * 10, 50), max(n, k))
    bin_width = (max_s - min_s) / num_bins
    counts = [0] * num_bins
    for score in task_scores:
        b = int((score - min_s) / bin_width)
        if b >= num_bins:
            b = num_bins - 1
        counts[b] += 1

    cum_sqrt: list[float] = []
    running = 0.0
    for c in counts:
        running += math.sqrt(c)
        cum_sqrt.append(running)
    total_sqrt = cum_sqrt[-1]

    # Select k - 1 cutpoints along the cumulative sqrt(f) scale.
    cuts: list[float] = []
    for h in range(1, k):
        target = (h * total_sqrt) / k
        bin_idx = 0
        while bin_idx < num_bins - 1 and cum_sqrt[bin_idx] < target:
            bin_idx += 1
        cuts.append(min_s + (bin_idx + 1) * bin_width)

    strata: list[list[int]] = [[] for _ in range(k)]
    for idx, score in enumerate(task_scores):
        h = 0
        while h < len(cuts) and score > cuts[h]:
            h += 1
        strata[h].append(idx)

    # Drop any empty strata caused by extreme score clustering.
    non_empty = [s for s in strata if s]
    if len(non_empty) == 1 and k > 1:
        ordered = sorted(range(n), key=lambda i: task_scores[i])
        return [ordered[(i * n) // k : ((i + 1) * n) // k] for i in range(k)]
    return non_empty


def dalenius_hodges_cost_neyman(
    task_scores: Sequence[float],
    task_costs: Sequence[float],
    sample_size: int,
    *,
    num_strata: int = 4,
    seed: int = 0,
) -> list[int]:
    """Select task indices via Dalenius-Hodges stratification and cost-aware Neyman allocation.

    Builds up to ``num_strata`` strata on ``task_scores`` with the cumulative ``sqrt(f)``
    rule and allocates sample counts proportionally to ``N_h * S_h / sqrt(c_h)`` (subject
    to ``min(2, N_h) <= n_h <= N_h`` whenever budget permits, so every stratum with at
    least two items yields an unbiased variance estimate). Samples without replacement
    inside each stratum using ``seed``.
    """
    n_pop = len(task_scores)
    if len(task_costs) != n_pop:
        raise ValueError("task_scores and task_costs must have the same length")
    if sample_size < 0 or sample_size > n_pop:
        raise ValueError(f"sample_size must be in [0, {n_pop}], got {sample_size}")
    if num_strata <= 0:
        raise ValueError(f"num_strata must be positive, got {num_strata}")
    if any(c <= 0.0 for c in task_costs):
        raise ValueError("all task_costs must be positive")
    if sample_size == 0:
        return []
    if sample_size == n_pop:
        return list(range(n_pop))

    strata = _dalenius_hodges_strata(task_scores, num_strata)
    k = len(strata)

    # Compute stratum sizes, standard deviations, and mean costs.
    pop_sizes = [len(s) for s in strata]
    raw_weights: list[float] = []
    for s in strata:
        scores_h = [float(task_scores[i]) for i in s]
        costs_h = [float(task_costs[i]) for i in s]
        _, var_h = _sample_mean_and_var(scores_h)
        sd_h = math.sqrt(var_h)
        mean_cost_h = math.fsum(costs_h) / len(costs_h)
        raw_weights.append(len(s) * sd_h / math.sqrt(mean_cost_h))

    # If all stratum SDs vanish, fall back to proportional-to-N_h / sqrt(c_h) allocation.
    if math.fsum(raw_weights) == 0.0:
        raw_weights = [len(s) / math.sqrt(math.fsum(task_costs[i] for i in s) / len(s)) for s in strata]

    # Minimum per-stratum allocation: 2 if budget allows, else 1 if budget allows, else 0.
    min_per_stratum = 2 if sample_size >= sum(min(2, sz) for sz in pop_sizes) else (1 if sample_size >= k else 0)
    alloc = [min(min_per_stratum, sz) for sz in pop_sizes]
    remaining = sample_size - sum(alloc)

    # Iteratively distribute remaining sample budget subject to n_h <= N_h.
    while remaining > 0:
        active = [h for h in range(k) if alloc[h] < pop_sizes[h]]
        if not active:
            break
        w_sum = math.fsum(raw_weights[h] for h in active)
        if w_sum == 0.0:
            shares = [remaining / len(active) for _ in active]
        else:
            shares = [remaining * raw_weights[h] / w_sum for h in active]

        # Cap any stratum that would exceed its population size first.
        capped_any = False
        for h, share in zip(active, shares):
            cap_add = pop_sizes[h] - alloc[h]
            if share >= cap_add:
                alloc[h] = pop_sizes[h]
                remaining -= cap_add
                capped_any = True
        if capped_any:
            continue

        # Largest-remainder integer rounding for the uncapped active strata.
        floors = [math.floor(s) for s in shares]
        for h, fl in zip(active, floors):
            alloc[h] += fl
            remaining -= fl
        if remaining > 0:
            remainders = sorted(
                ((shares[idx] - floors[idx], active[idx]) for idx in range(len(active))),
                key=lambda pair: (-pair[0], pair[1]),
            )
            for _, h in remainders[:remaining]:
                alloc[h] += 1
            remaining = 0

    rng = random.Random(seed)
    selected: list[int] = []
    for s, n_h in zip(strata, alloc):
        if n_h == len(s):
            selected.extend(s)
        elif n_h > 0:
            selected.extend(rng.sample(s, n_h))
    selected.sort()
    return selected


def stratified_mean_and_se(
    stratum_values: Sequence[Sequence[float]],
    stratum_sizes: Sequence[int],
) -> tuple[float, float]:
    """Finite-population stratified Horvitz-Thompson mean and standard error.

    Each entry ``stratum_values[h]`` holds the ``n_h`` sampled observations from stratum
    ``h`` whose finite population size is ``N_h = stratum_sizes[h]``:

        y_hat = sum_h (N_h / N) * mean_h
        Var(y_hat) = sum_h (N_h / N)^2 * (1 - n_h / N_h) * s_h^2 / n_h

    Returns ``(mean, se)``. If any unsampled or single-sample stratum has ``n_h < N_h``
    and ``n_h < 2``, ``se`` is ``inf``.
    """
    if len(stratum_values) != len(stratum_sizes):
        raise ValueError("stratum_values and stratum_sizes must have the same length")
    if not stratum_sizes:
        raise ValueError("at least one stratum is required")
    if any(sz <= 0 for sz in stratum_sizes):
        raise ValueError("all stratum_sizes must be positive")

    total_pop = sum(stratum_sizes)
    mean = 0.0
    var_sum = 0.0
    se_undef = False

    for vals, pop_h in zip(stratum_values, stratum_sizes):
        n_h = len(vals)
        if n_h == 0:
            raise ValueError("every stratum must have at least one sampled observation")
        if n_h > pop_h:
            raise ValueError(f"stratum sample size {n_h} exceeds stratum size {pop_h}")
        w_h = pop_h / total_pop
        mean_h, var_h = _sample_mean_and_var(vals)
        mean += w_h * mean_h
        if n_h < pop_h:
            if n_h < 2:
                se_undef = True
            else:
                fpc_h = 1.0 - n_h / pop_h
                var_sum += (w_h * w_h) * fpc_h * var_h / n_h

    return mean, (math.inf if se_undef else math.sqrt(max(0.0, var_sum)))


def cf_pai_weights(
    uncertainties: Sequence[float],
    costs: Sequence[float],
    sample_size: int,
    *,
    min_prob: float = 0.10,
) -> list[float]:
    """Compute cost-aware Prediction-Powered Active Inference inclusion probabilities.

    Targets ``pi_i proportional to uncertainties[i] / sqrt(costs[i])`` projected onto the
    box ``[min_prob, 1.0]`` so that ``sum_i pi_i == sample_size``. When ``sample_size / N``
    is smaller than ``min_prob``, the floor is lowered to ``sample_size / N`` to keep the
    budget feasible.
    """
    n = len(uncertainties)
    if len(costs) != n:
        raise ValueError("uncertainties and costs must have the same length")
    if sample_size < 0 or sample_size > n:
        raise ValueError(f"sample_size must be in [0, {n}], got {sample_size}")
    if not (0.0 <= min_prob <= 1.0):
        raise ValueError(f"min_prob must be in [0, 1], got {min_prob}")
    if any(not math.isfinite(u) or u < 0.0 for u in uncertainties):
        raise ValueError("all uncertainties must be finite and non-negative")
    if any(not math.isfinite(c) or c <= 0.0 for c in costs):
        raise ValueError("all costs must be finite and positive")
    if n == 0:
        return []
    if sample_size == 0:
        return [0.0] * n
    if sample_size == n:
        return [1.0] * n

    floor = min(min_prob, sample_size / n)
    # Work in log-space so extreme uncertainty/cost ratios never overflow or underflow.
    log_scores: list[float | None] = [
        math.log(float(u)) - 0.5 * math.log(float(c)) if u > 0.0 else None for u, c in zip(uncertainties, costs)
    ]
    pos_logs = [ls for ls in log_scores if ls is not None]
    if not pos_logs:
        return [sample_size / n] * n

    # If saturating every positive-score item to 1.0 while holding zero-score items at
    # `floor` still undershoots `sample_size`, set positive-score items to 1.0 and spread
    # the remaining budget uniformly across the zero-score items.
    target = float(sample_size)
    n_pos = len(pos_logs)
    n_zero = n - n_pos
    if n_pos + n_zero * floor <= target:
        zero_prob = (target - n_pos) / n_zero
        return [1.0 if ls is not None else zero_prob for ls in log_scores]

    def _prob(ls: float | None, log_lam: float) -> float:
        if ls is None:
            return floor
        x = log_lam + ls
        if x >= 0.0:
            return 1.0
        return max(floor, math.exp(x))

    # Find log_lam such that sum_i clip(exp(log_lam + log_score_i), floor, 1.0) == sample_size.
    lo = (math.log(floor) - 1e-9 if floor > 0.0 else -750.0) - max(pos_logs)
    hi = -min(pos_logs) + 1e-9
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        total = math.fsum(_prob(ls, mid) for ls in log_scores)
        if total < target:
            lo = mid
        else:
            hi = mid

    log_lam = 0.5 * (lo + hi)
    return [_prob(ls, log_lam) for ls in log_scores]


def cf_pai_estimate(
    predictions: Sequence[float],
    sampled_indices: Sequence[int],
    sampled_rewards: Sequence[float],
    inclusion_probs: Sequence[float],
) -> tuple[float, float]:
    """Single-wave cost-aware Prediction-Powered Active Inference mean and standard error.

    Combines the full-population auxiliary predictions ``f_i = predictions[i]`` with
    inverse-probability weighted residuals on the sampled subset ``S``:

        theta_hat = (1 / N) * sum_{i=1}^N f_i
                    + (1 / N) * sum_{i in S} (y_i - f_i) / pi_i

    Uses the design-based Horvitz-Thompson / Poisson variance estimator on the residual
    terms, ``Var(theta_hat) = (1 / N^2) * sum_{i in S} (1 - pi_i) * ((y_i - f_i) / pi_i)^2``,
    with a small-sample fallback to the sample variance of ``(y_i - f_i) / pi_i`` when
    residuals are constant or all ``pi_i == 1``.
    """
    n_pop = len(predictions)
    if n_pop == 0:
        raise ValueError("predictions must be non-empty")
    if len(inclusion_probs) != n_pop:
        raise ValueError("inclusion_probs must have the same length as predictions")
    if len(sampled_indices) != len(sampled_rewards):
        raise ValueError("sampled_indices and sampled_rewards must have the same length")
    if len(set(sampled_indices)) != len(sampled_indices):
        raise ValueError("sampled_indices must not contain duplicates")

    pred_mean = math.fsum(predictions) / n_pop
    if not sampled_indices:
        return pred_mean, math.inf

    weighted_residuals: list[float] = []
    var_terms: list[float] = []
    for idx, y_i in zip(sampled_indices, sampled_rewards):
        if not (0 <= idx < n_pop):
            raise ValueError(f"sampled index {idx} out of range [0, {n_pop})")
        pi_i = float(inclusion_probs[idx])
        if not (0.0 < pi_i <= 1.0):
            raise ValueError(f"inclusion_probs[{idx}] must be in (0, 1], got {pi_i}")
        resid = float(y_i) - float(predictions[idx])
        w_resid = resid / pi_i
        weighted_residuals.append(w_resid)
        var_terms.append((1.0 - pi_i) * w_resid * w_resid)

    estimate = pred_mean + math.fsum(weighted_residuals) / n_pop

    if len(sampled_indices) == n_pop:
        return estimate, 0.0

    # Poisson-sampling design variance estimator of the IPW residual correction.
    var_est = math.fsum(var_terms) / (n_pop * n_pop)
    return estimate, math.sqrt(max(0.0, var_est))


def _pseudo_el_log_ratio(
    values: Sequence[float],
    norm_weights: Sequence[float],
    theta: float,
) -> float:
    """Evaluate ``-2 * log_EL(theta) = 2 * n * sum_i d_i * log(1 + lam * (y_i - theta))``."""
    diffs = [y - theta for y in values]
    min_d = min(diffs)
    max_d = max(diffs)
    if min_d >= 0.0 or max_d <= 0.0:
        return math.inf

    # Domain of lam: 1 + lam * d_i > 0 for all i  <=>  -1 / max_d < lam < -1 / min_d.
    lam_lo = -1.0 / max_d
    lam_hi = -1.0 / min_d

    # Solve g(lam) = sum_i d_i * w_i / (1 + lam * d_i) == 0.
    # g'(lam) = -sum_i d_i^2 * w_i / (1 + lam * d_i)^2 < 0, so g is strictly decreasing.
    def _g(lam: float) -> float:
        return math.fsum(w * d / (1.0 + lam * d) for w, d in zip(norm_weights, diffs))

    # Bracket away from the poles.
    eps_lo = (lam_hi - lam_lo) * 1e-12
    lo = lam_lo + eps_lo
    hi = lam_hi - eps_lo

    # Tighten bracket monotonically if needed.
    while _g(lo) < 0.0 and (lo - lam_lo) > 1e-15 * abs(lam_lo):
        lo = 0.5 * (lam_lo + lo)
    while _g(hi) > 0.0 and (lam_hi - hi) > 1e-15 * abs(lam_hi):
        hi = 0.5 * (hi + lam_hi)

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = _g(mid)
        if abs(val) <= 1e-13:
            lo = hi = mid
            break
        if val > 0.0:
            lo = mid
        else:
            hi = mid

    lam = 0.5 * (lo + hi)
    # Return unscaled 2 * sum_i w_i * log(1 + lam * d_i); caller multiplies by effective n.
    return 2.0 * math.fsum(w * math.log1p(lam * d) for w, d in zip(norm_weights, diffs))


def pseudo_el_ci(
    values: Sequence[float],
    weights: Sequence[float],
    population_size: int,
    *,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Chen-Sitter (1999) finite-population Pseudo Empirical Likelihood confidence interval.

    Inverts the scaled pseudo empirical likelihood ratio statistic

        r_PEL(theta) = 2 * n_eff * sum_i d_i * log(1 + lam(theta) * (y_i - theta)) <= chi2_{1, 1-alpha}

    where ``d_i = weights[i] / sum(weights)`` and ``n_eff`` incorporates the design effect
    of unequal sampling weights and the finite-population correction ``(1 - n / N)``:

        n_eff = n / (deff * (1 - n / N)),   deff = n * sum_i d_i^2.

    Because the empirical likelihood is only finite inside the convex hull of the observed
    values, the returned ``(low, high)`` interval is guaranteed to lie inside
    ``[min(values), max(values)]``.
    """
    n = len(values)
    _validate_population(n, population_size)
    if len(weights) != n:
        raise ValueError("values and weights must have the same length")
    if n == 0:
        raise ValueError("values must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if any(w <= 0.0 for w in weights):
        raise ValueError("all weights must be positive")

    fvals = [float(v) for v in values]
    w_sum = math.fsum(weights)
    norm_w = [float(w) / w_sum for w in weights]
    theta_hat = math.fsum(w * v for w, v in zip(norm_w, fvals))

    y_min = min(fvals)
    y_max = max(fvals)

    # Full census or degenerate constant observations: exact point interval.
    if n == population_size or y_max <= y_min:
        return (theta_hat, theta_hat)

    if n < 2:
        return (y_min, y_max)

    # Wu & Rao (2006) scaling factor combining Kish design effect and finite-population correction.
    fpc = max(0.0, 1.0 - n / population_size)
    deff = n * math.fsum(w * w for w in norm_w)
    scale = n / (deff * fpc)
    z_crit = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    chi2_crit = z_crit * z_crit

    # Bisect lower bound on [y_min, theta_hat] and upper bound on [theta_hat, y_max].
    def _exceeds(theta: float) -> bool:
        return scale * _pseudo_el_log_ratio(fvals, norm_w, theta) > chi2_crit

    lo_l, lo_r = y_min, theta_hat
    for _ in range(64):
        mid = 0.5 * (lo_l + lo_r)
        if _exceeds(mid):
            lo_l = mid
        else:
            lo_r = mid
    low = max(y_min, min(theta_hat, 0.5 * (lo_l + lo_r)))

    hi_l, hi_r = theta_hat, y_max
    for _ in range(64):
        mid = 0.5 * (hi_l + hi_r)
        if _exceeds(mid):
            hi_r = mid
        else:
            hi_l = mid
    high = min(y_max, max(theta_hat, 0.5 * (hi_l + hi_r)))

    return (low, high)
