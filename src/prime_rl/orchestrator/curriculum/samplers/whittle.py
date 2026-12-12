"""Adaptive per-task rollout sampler using restless solvability beliefs and Whittle indices."""

from __future__ import annotations

import heapq
import math
from collections import Counter, deque
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import verifiers.v1 as vf

from prime_rl.orchestrator.algo.base import iter_trainable_traces
from prime_rl.orchestrator.algo.routing import assign_advantage
from prime_rl.orchestrator.credit import SHAPED_REWARD_KEY
from prime_rl.orchestrator.curriculum.samplers.base import TaskSampler
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.configs.components.orchestrator.curriculum import WhittleSamplerConfig
    from prime_rl.env.heads import EpisodeHead, TraceHead

_RHO_INIT = 0.85
_ALPHA_0 = 1.0
_BETA_0 = 3.0
_MIN_RHO = 1e-4
_DELTA = 0.85
_NU = 1.0
_SIGMA_DRIFT = 0.10
_RHO_CONF = 0.85
_N_VIRT_MAX = 25.0
_WEIGHT_EMA_DECAY = 0.85
_WEIGHT_SCALE_FLOOR = 0.25
_MAX_WEIGHT = 4.0
_INIT_TOKENS = 250.0
_TOKEN_EMA_DECAY = 0.7
_MAX_CONSECUTIVE_EMPTY_GROUPS = 2


def _beta_fail_moment(alpha: float, beta: float, m: int) -> float:
    """E[(1 - p)^m] under Beta(alpha, beta)."""
    if m <= 0:
        return 1.0
    log_p = math.lgamma(beta + m) - math.lgamma(beta) + math.lgamma(alpha + beta) - math.lgamma(alpha + beta + m)
    return math.exp(log_p)


def _whittle_eff_rho(rho: float, l0: float, eps: float, delta: float) -> float:
    """Closed-form renewal approximation to the restless solvability Whittle effective belief."""
    if rho <= 0.0:
        return 0.0
    if rho >= 1.0 - 1e-12:
        return 1.0
    if eps <= 0.0 or delta <= 0.0 or rho * (1.0 - l0) <= eps:
        return rho
    alpha_w = math.log(delta) / math.log(1.0 - eps)
    t0 = rho + (1.0 - rho) * eps
    q0 = max(1e-15, 1.0 - rho * (1.0 - l0))
    q1 = max(1e-15, 1.0 - t0 * (1.0 - l0))
    m0 = 1.0 - (q0 ** (1.0 + alpha_w))
    m1 = (1.0 - (q1 ** (1.0 + alpha_w))) / delta
    denom_m = m1 - m0
    if denom_m <= 1e-15:
        return rho
    psi = rho - eps * (1.0 - rho) * m0 / denom_m
    if psi <= 0.0:
        return rho
    num = (1.0 - delta * l0) * psi
    den = (1.0 - delta) + delta * (1.0 - l0) * psi
    return max(rho, min(1.0, num / den))


def _r_quad_pkpo(
    p: float,
    k: int,
    n_virt: float,
    w_pkpo: float,
    *,
    filter_constant_groups: bool = False,
) -> float:
    """Expected quadratic improvement for a pass@K-weighted group of size k."""
    if k < 1 or w_pkpo <= 0.0 or p <= 1e-9 or p >= 1.0 - 1e-9:
        return 0.0
    eff_denom = (k - 1.0) + max(0.0, n_virt)
    if eff_denom <= 1e-12:
        return 0.0
    v = p * (1.0 - p)
    g = v * v
    a = v * (_NU + (1.0 - 2.0 * p) ** 2)
    c = v * (_NU + 2.0 * v)
    dk = g + a / k + c / (k * eff_denom)
    val = float((w_pkpo * w_pkpo) * (g * g) / dk)
    if filter_constant_groups:
        val *= max(0.0, 1.0 - (1.0 - p) ** k - p**k)
    return val


class WhittleSampler(TaskSampler):
    """Allocate variable rollouts per task using a restless solvability and Beta pass-rate belief."""

    def __init__(
        self,
        config: WhittleSamplerConfig,
        tasks: Sequence[vf.Task] | Iterator[vf.Task],
    ) -> None:
        if not isinstance(tasks, Sequence):
            raise ValueError("WhittleSampler requires a finite taskset")
        self.tasks = tuple(tasks)
        if not self.tasks:
            raise ValueError("WhittleSampler requires at least one task")

        self.keys = [task.key for task in self.tasks]
        duplicates = {key for key, count in Counter(self.keys).items() if count > 1}
        if duplicates:
            raise ValueError(f"Task keys must be unique within a taskset: {sorted(duplicates)}")
        self.tasks_by_key = dict(zip(self.keys, self.tasks))
        self.key_to_idx = {key: idx for idx, key in enumerate(self.keys)}

        self.config = config
        self.num_tasks = len(self.tasks)
        self.rng = np.random.default_rng(config.seed)

        self.rho = np.full(self.num_tasks, _RHO_INIT, dtype=np.float64)
        self.alpha = np.full(self.num_tasks, _ALPHA_0, dtype=np.float64)
        self.beta = np.full(self.num_tasks, _BETA_0, dtype=np.float64)
        self.total_successes = np.zeros(self.num_tasks, dtype=np.float64)
        self.mean_tokens = np.full(self.num_tasks, _INIT_TOKENS, dtype=np.float64)
        self.token_obs = np.zeros(self.num_tasks, dtype=np.int64)
        self.consecutive_empty = np.zeros(self.num_tasks, dtype=np.int64)

        self._step_count = 0
        self._last_step: int | None = None
        self._pkpo_scale_ema: float | None = None
        self._plan_queue: deque[tuple[int, int, float]] = deque()
        self._prior_snapshots: dict[str, dict[str, float | bool]] = {}
        self._unkeyed_snapshots: dict[int, deque[dict[str, float | bool]]] = {}
        self._inflight_groups: dict[str, tuple[int, int]] = {}
        self._inflight_k = np.zeros(self.num_tasks, dtype=np.int64)

        # Windowed metrics cleared on metrics() read.
        self._win_groups = 0
        self._win_k_sum = 0
        self._win_k1_groups = 0
        self._win_weight_sum = 0.0
        self._win_weight_cnt = 0

    def _current_pkpo_scale(self) -> float:
        if self._pkpo_scale_ema is None:
            m0 = _beta_fail_moment(_ALPHA_0, _BETA_0, self.config.target_k - 1)
            w0 = _RHO_INIT * (self.config.target_k * m0 + self.config.pass1_mix)
            return max(_WEIGHT_SCALE_FLOOR, float(w0))
        return max(_WEIGHT_SCALE_FLOOR, float(self._pkpo_scale_ema))

    def _predict_step(self) -> None:
        self._step_count += 1
        disc = self.config.discount
        if disc < 1.0:
            alpha_disc = _ALPHA_0 + disc * (self.alpha - _ALPHA_0)
            beta_disc = _BETA_0 + disc * (self.beta - _BETA_0)
        else:
            alpha_disc = self.alpha
            beta_disc = self.beta

        eps = self.config.wakeup_prob
        if eps > 0.0:
            new_rho = np.clip(self.rho + (1.0 - self.rho) * eps, _MIN_RHO, 1.0)
            w_wake = ((1.0 - self.rho) * eps) / np.maximum(new_rho, 1e-12)
            self.alpha = (1.0 - w_wake) * alpha_disc + w_wake * _ALPHA_0
            self.beta = (1.0 - w_wake) * beta_disc + w_wake * _BETA_0
            self.rho = new_rho
        else:
            self.alpha = alpha_disc
            self.beta = beta_disc

    def _advance_to_step(self, step: int) -> None:
        if self._last_step is None:
            self._last_step = step
            return
        if step > self._last_step:
            for _ in range(step - self._last_step):
                self._predict_step()
            self._last_step = step
            self._plan_queue.clear()

    def _release_inflight(self, group_id: str | None) -> None:
        if group_id is None:
            return
        entry = self._inflight_groups.pop(group_id, None)
        if entry is not None:
            idx, rollouts = entry
            self._inflight_k[idx] = max(0, int(self._inflight_k[idx]) - rollouts)

    def _snapshot_prior(self, idx: int) -> dict[str, float | bool]:
        r = float(self.rho[idx])
        a = float(self.alpha[idx])
        b = float(self.beta[idx])
        ab = a + b
        mu1 = min(max(a / ab, 1e-4), 1.0 - 1e-4)
        v1 = (a * b) / (ab * ab * (ab + 1.0))
        b0 = r * mu1
        v_hat = r * max(0.0, mu1 * (1.0 - mu1) - v1)
        tau2 = r * v1 + r * (1.0 - r) * (mu1 * mu1) + (_SIGMA_DRIFT**2)

        confirmed = bool(self.total_successes[idx] > 0.0 and r >= _RHO_CONF)
        n_hat = 0.0 if not confirmed else float(min(max(v_hat / max(tau2, 1e-6), 0.0), _N_VIRT_MAX))
        w_slab = self.config.target_k * _beta_fail_moment(a, b, self.config.target_k - 1) + self.config.pass1_mix

        return {
            "rho": r,
            "alpha": a,
            "beta": b,
            "mu1": mu1,
            "b0": b0,
            "confirmed": confirmed,
            "n_hat": n_hat,
            "pkpo_scale": self._current_pkpo_scale(),
            "w_pkpo_prior": float(r * w_slab),
        }

    def _priority_costs(self) -> np.ndarray | None:
        if self.config.cost_exponent <= 0.0:
            return None
        med = max(float(np.median(self.mean_tokens)), 1.0)
        return np.maximum(self.mean_tokens / med, 0.25) ** self.config.cost_exponent

    def _build_plan_heap(
        self,
        snaps: list[dict[str, float | bool]],
        r_tables: list[list[float]],
        k_los: list[int],
        pri_costs: np.ndarray | None,
        budget: int,
        *,
        respect_inflight: bool,
    ) -> tuple[list[tuple[float, int, int, int]], list[int]]:
        k_max = self.config.k_max
        eps = self.config.wakeup_prob
        heap: list[tuple[float, int, int, int]] = []
        base_ks = [0] * self.num_tasks

        for idx in range(self.num_tasks):
            if self.consecutive_empty[idx] >= _MAX_CONSECUTIVE_EMPTY_GROUPS:
                continue
            snap = snaps[idx]
            r_i = float(snap["rho"])
            if r_i <= 1e-12:
                continue

            in_k = int(self._inflight_k[idx]) if respect_inflight else 0
            if in_k >= k_max:
                continue
            base_ks[idx] = in_k

            k_lo = k_los[idx]
            rem_cap = min(k_max - in_k, budget)
            if rem_cap < k_lo:
                continue

            r_vals = r_tables[idx]
            pri_c = float(pri_costs[idx]) if pri_costs is not None else 1.0
            best_add = k_lo
            best_rate = -1.0

            if in_k == 0:
                a_i = float(snap["alpha"])
                b_i = float(snap["beta"])
                ab = a_i + b_i
                l0 = 1.0
                for k in range(1, rem_cap + 1):
                    l0 *= (b_i + k - 1.0) / (ab + k - 1.0)
                    if k < k_lo:
                        continue
                    rk = r_vals[k]
                    if rk <= 1e-15:
                        continue
                    rho_eff = _whittle_eff_rho(r_i, l0, eps, _DELTA)
                    rate = (rho_eff * rk) / (k * pri_c)
                    if rate > best_rate:
                        best_rate = rate
                        best_add = k
            else:
                r_base = r_vals[in_k]
                for add_k in range(k_lo, rem_cap + 1):
                    gain = r_vals[in_k + add_k] - r_base
                    if gain <= 1e-15:
                        continue
                    rate = (r_i * gain) / (add_k * pri_c)
                    if rate > best_rate:
                        best_rate = rate
                        best_add = add_k

            if best_rate > 1e-12 and best_add <= budget:
                heapq.heappush(heap, (-best_rate, idx, in_k, in_k + best_add))

        return heap, base_ks

    def _plan_batch(self) -> None:
        k_min = self.config.k_min
        k_max = self.config.k_max
        budget = min(self.config.budget, self.num_tasks * k_max)
        target_k = self.config.target_k
        pass1_mix = self.config.pass1_mix
        pri_costs = self._priority_costs()
        jitters = 1.0 + 1e-9 * self.rng.random(self.num_tasks)

        snaps: list[dict[str, float | bool]] = []
        r_tables: list[list[float]] = []
        k_los: list[int] = []

        for idx in range(self.num_tasks):
            snap = self._snapshot_prior(idx)
            snaps.append(snap)
            r_i = float(snap["rho"])
            mu1 = float(snap["mu1"])
            confirmed = bool(snap["confirmed"])
            n_hat = float(snap["n_hat"])

            # Single-rollout groups require prior confirmation and advantage overrides.
            allow_k1 = confirmed and n_hat > 0.0 and k_min <= 1 and self.config.override_advantages
            k_lo = 1 if allow_k1 else max(2, k_min)
            k_los.append(k_lo)

            w_alloc = r_i * (target_k * ((1.0 - mu1) ** (target_k - 1)) + pass1_mix)
            jit = float(jitters[idx])
            n_virt = n_hat if self.config.override_advantages else 0.0
            filter_const = not self.config.override_advantages
            r_vals = [0.0] * (k_max + 1)
            for k in range(1, k_max + 1):
                r_vals[k] = _r_quad_pkpo(mu1, k, n_virt, w_alloc, filter_constant_groups=filter_const) * jit
            r_tables.append(r_vals)

        alloc: dict[int, int] = {}
        remaining = budget

        # When both observed and never-observed tasks exist, reserve part of the batch to probe
        # unseen tasks so confirmed frontier tasks cannot permanently starve newly added tasks.
        if self.config.unseen_probe_frac > 0.0 and bool(np.any(self.token_obs > 0)):
            unseen = [
                idx
                for idx in range(self.num_tasks)
                if self.token_obs[idx] == 0
                and self.consecutive_empty[idx] == 0
                and self._inflight_k[idx] == 0
                and float(snaps[idx]["rho"]) > 1e-12
            ]
            if unseen:
                probe_rem = min(remaining, int(round(budget * self.config.unseen_probe_frac)))
                eps = self.config.wakeup_prob
                for idx_raw in self.rng.permutation(unseen):
                    idx = int(idx_raw)
                    k_lo = k_los[idx]
                    k_hi = min(k_max, probe_rem)
                    if k_hi < k_lo:
                        break
                    snap = snaps[idx]
                    r_i = float(snap["rho"])
                    a_i = float(snap["alpha"])
                    b_i = float(snap["beta"])
                    ab = a_i + b_i
                    pri_c = float(pri_costs[idx]) if pri_costs is not None else 1.0
                    r_vals = r_tables[idx]
                    l0 = 1.0
                    best_k = k_lo
                    best_rate = -1.0
                    for k in range(1, k_hi + 1):
                        l0 *= (b_i + k - 1.0) / (ab + k - 1.0)
                        if k < k_lo:
                            continue
                        rk = r_vals[k]
                        if rk <= 1e-15:
                            continue
                        rate = (_whittle_eff_rho(r_i, l0, eps, _DELTA) * rk) / (k * pri_c)
                        if rate > best_rate:
                            best_rate = rate
                            best_k = k
                    alloc[idx] = best_k
                    probe_rem -= best_k
                    remaining -= best_k

        heap, base_ks = self._build_plan_heap(
            snaps, r_tables, k_los, pri_costs, max(remaining, 1), respect_inflight=True
        )
        if not heap:
            # Every task already has >= k_max rollouts in flight (e.g. tiny tasksets under high concurrency).
            heap, base_ks = self._build_plan_heap(
                snaps, r_tables, k_los, pri_costs, max(remaining, 1), respect_inflight=False
            )
        if alloc:
            heap = [item for item in heap if item[1] not in alloc]
            heapq.heapify(heap)

        while heap and remaining > 0:
            _, idx, cur_k, nxt_k = heapq.heappop(heap)
            cost = nxt_k - cur_k
            if cost > remaining:
                continue
            alloc[idx] = nxt_k - base_ks[idx]
            remaining -= cost
            if nxt_k < k_max and remaining >= 1:
                r_vals = r_tables[idx]
                pri_c = float(pri_costs[idx]) if pri_costs is not None else 1.0
                gain = (float(self.rho[idx]) * (r_vals[nxt_k + 1] - r_vals[nxt_k])) / pri_c
                if gain > 1e-12:
                    heapq.heappush(heap, (-gain, idx, nxt_k, nxt_k + 1))

        if not alloc:
            eligible = np.flatnonzero(self.consecutive_empty < _MAX_CONSECUTIVE_EMPTY_GROUPS)
            idx = int(self.rng.choice(eligible)) if len(eligible) > 0 else int(self.rng.integers(0, self.num_tasks))
            alloc[idx] = min(max(2, k_min), budget)

        # Update causal weight normalization across the planned batch before rollouts run.
        tot_k = sum(alloc.values())
        if tot_k > 0:
            plan_mean_w = sum(k_i * float(snaps[idx]["w_pkpo_prior"]) for idx, k_i in alloc.items()) / float(tot_k)
            if self._pkpo_scale_ema is None:
                self._pkpo_scale_ema = plan_mean_w
            else:
                self._pkpo_scale_ema = (
                    _WEIGHT_EMA_DECAY * self._pkpo_scale_ema + (1.0 - _WEIGHT_EMA_DECAY) * plan_mean_w
                )
        scale_now = self._current_pkpo_scale()
        for idx, k_i in alloc.items():
            self._plan_queue.append((idx, k_i, scale_now))

    def next_with_rollouts(
        self,
        *,
        step: int,
        default_group_size: int,
        group_id: str | None = None,
    ) -> tuple[vf.Task, int]:
        self._advance_to_step(step)
        if not self._plan_queue:
            self._plan_batch()
        idx, k_i, pkpo_scale = self._plan_queue.popleft()
        snap = self._snapshot_prior(idx)
        snap["pkpo_scale"] = pkpo_scale
        if group_id is not None:
            self._prior_snapshots[group_id] = snap
            self._inflight_groups[group_id] = (idx, k_i)
            self._inflight_k[idx] += k_i
        else:
            self._unkeyed_snapshots.setdefault(idx, deque()).append(snap)
        return self.tasks[idx], k_i

    def on_group_opened(
        self,
        group_id: str,
        *,
        task_key: str | None,
        rollouts: int,
        step: int | None = None,
    ) -> None:
        if step is not None:
            self._advance_to_step(step)
        if task_key is None or group_id in self._inflight_groups:
            return
        idx = self.key_to_idx.get(task_key)
        if idx is None:
            return
        self._prior_snapshots[group_id] = self._snapshot_prior(idx)
        self._inflight_groups[group_id] = (idx, rollouts)
        self._inflight_k[idx] += rollouts

    def on_group_closed(self, group_id: str, *, task_key: str | None, rollouts: int) -> None:
        self._prior_snapshots.pop(group_id, None)
        self._release_inflight(group_id)

    def __next__(self) -> vf.Task:
        next_step = (
            self._last_step
            if self._plan_queue and self._last_step is not None
            else (0 if self._last_step is None else self._last_step + 1)
        )
        task, _ = self.next_with_rollouts(step=next_step, default_group_size=self.config.k_min)
        return task

    def find_task(self, key: str) -> vf.Task | None:
        return self.tasks_by_key.get(key)

    def _compute_advantages(
        self,
        shaped_rewards: np.ndarray,
        raw_rewards: np.ndarray,
        snap: dict[str, float | bool],
    ) -> tuple[list[float], float]:
        k = len(shaped_rewards)
        confirmed = bool(snap["confirmed"])
        r_prior = float(snap["rho"])
        a_prior = float(snap["alpha"])
        b_prior = float(snap["beta"])
        b0 = float(snap["b0"])
        n_hat = float(snap["n_hat"])
        target_k = self.config.target_k
        pass1_mix = self.config.pass1_mix
        pkpo_scale = max(1e-6, float(snap["pkpo_scale"]))

        if k == 1:
            if not confirmed:
                return [0.0], 0.0
            phi_0 = _beta_fail_moment(a_prior, b_prior, target_k - 1)
            w_norm = min(_MAX_WEIGHT, (r_prior * (target_k * phi_0 + pass1_mix)) / pkpo_scale)
            return [float(w_norm * (shaped_rewards[0] - b0))], float(w_norm)

        tot_shaped = float(shaped_rewards.sum())
        r_loo = (tot_shaped - shaped_rewards) / float(k - 1)
        if not confirmed:
            base_adv = shaped_rewards - r_loo
        else:
            omega = float((k - 1.0) / ((k - 1.0) + max(0.0, n_hat)))
            base_adv = shaped_rewards - ((1.0 - omega) * b0 + omega * r_loo)

        l0_loo = _beta_fail_moment(a_prior, b_prior, k - 1)
        rho_s0 = (r_prior * l0_loo) / max(1e-15, (1.0 - r_prior) + r_prior * l0_loo)
        tot_raw = float(raw_rewards.sum())

        advs_out: list[float] = []
        w_norms: list[float] = []
        for j in range(k):
            s_loo = max(0.0, min(float(k - 1), tot_raw - float(raw_rewards[j])))
            f_loo = float(k - 1) - s_loo
            rho_j = 1.0 if s_loo > 0.0 else rho_s0
            phi_j = _beta_fail_moment(a_prior + s_loo, b_prior + f_loo, target_k - 1)
            w_norm_j = min(_MAX_WEIGHT, (rho_j * (target_k * phi_j + pass1_mix)) / pkpo_scale)
            w_norms.append(float(w_norm_j))
            advs_out.append(float(w_norm_j * base_adv[j]))

        return advs_out, float(np.mean(w_norms))

    def observe(self, group: list[EpisodeHead]) -> None:
        task = group[0].task
        if task.key is None:
            raise ValueError("A finalized group is missing Task.key")
        group_id = group[0].group.id if group[0].group is not None else None
        idx = self.key_to_idx.get(task.key)
        if idx is None:
            self._prior_snapshots.pop(group_id, None) if group_id is not None else None
            self._release_inflight(group_id)
            return

        snap = self._prior_snapshots.pop(group_id, None) if group_id is not None else None
        self._release_inflight(group_id)
        if snap is None:
            q_snaps = self._unkeyed_snapshots.get(idx)
            snap = q_snaps.popleft() if q_snaps else self._snapshot_prior(idx)

        # Aggregate per episode so multi-trace episodes do not double-count Beta updates
        # or leak an episode's own reward into its leave-one-out baseline.
        by_episode: dict[str, list[TraceHead]] = {}
        for episode, trace in iter_trainable_traces(group):
            by_episode.setdefault(episode.id, []).append(trace)
        ep_trace_groups = list(by_episode.values())
        k = len(ep_trace_groups)
        if k == 0:
            self.consecutive_empty[idx] += 1
            if self.consecutive_empty[idx] == _MAX_CONSECUTIVE_EMPTY_GROUPS:
                get_logger().warning(
                    f"WhittleSampler quarantining task {task.key!r} after "
                    f"{_MAX_CONSECUTIVE_EMPTY_GROUPS} consecutive empty/errored groups"
                )
            return
        self.consecutive_empty[idx] = 0

        raw_rewards = np.clip(
            np.asarray(
                [float(np.mean([float(t.reward) for t in ep_traces])) for ep_traces in ep_trace_groups],
                dtype=np.float64,
            ),
            0.0,
            1.0,
        )
        shaped_rewards = np.asarray(
            [
                float(np.mean([float(t.info.get(SHAPED_REWARD_KEY, t.reward)) for t in ep_traces]))
                for ep_traces in ep_trace_groups
            ],
            dtype=np.float64,
        )

        if self.config.override_advantages:
            advs, mean_w = self._compute_advantages(shaped_rewards, raw_rewards, snap)
            for ep_traces, adv in zip(ep_trace_groups, advs, strict=True):
                for trace in ep_traces:
                    assign_advantage(trace, adv)
            self._win_weight_sum += mean_w
            self._win_weight_cnt += 1

        # Update restless solvability and Beta pass-rate belief.
        s = float(raw_rewards.sum())
        self.total_successes[idx] += s
        a = float(self.alpha[idx])
        b = float(self.beta[idx])
        r = float(self.rho[idx])
        if s > 0.0:
            self.rho[idx] = 1.0
            self.alpha[idx] = a + s
            self.beta[idx] = b + (k - s)
        else:
            l0 = _beta_fail_moment(a, b, k)
            denom = r * l0 + (1.0 - r)
            new_rho = (r * l0) / denom if denom > 0.0 else _MIN_RHO
            self.rho[idx] = max(_MIN_RHO, min(1.0, new_rho))
            self.beta[idx] = b + k

        # Track per-task completion token EMA for optional cost weighting.
        tok_sum = sum(
            sum(trace.num_output_tokens or trace.trainable_tokens for trace in ep_traces)
            for ep_traces in ep_trace_groups
        )
        if tok_sum > 0:
            avg_tok = max(1.0, float(tok_sum) / float(k))
            if self.token_obs[idx] == 0:
                self.mean_tokens[idx] = avg_tok
            else:
                self.mean_tokens[idx] = _TOKEN_EMA_DECAY * self.mean_tokens[idx] + (1.0 - _TOKEN_EMA_DECAY) * avg_tok
            self.token_obs[idx] += 1

        self._win_groups += 1
        self._win_k_sum += k
        if k == 1:
            self._win_k1_groups += 1

    def state_dict(self) -> dict[str, Any]:
        beliefs = {
            key: (
                float(self.rho[idx]),
                float(self.alpha[idx]),
                float(self.beta[idx]),
                float(self.total_successes[idx]),
                float(self.mean_tokens[idx]),
                int(self.token_obs[idx]),
            )
            for idx, key in enumerate(self.keys)
        }
        return {
            "rng": self.rng.bit_generator.state,
            "step_count": self._step_count,
            "last_step": self._last_step,
            "pkpo_scale_ema": self._pkpo_scale_ema,
            "beliefs": beliefs,
            "consecutive_empty": {
                key: int(self.consecutive_empty[idx])
                for idx, key in enumerate(self.keys)
                if self.consecutive_empty[idx] > 0
            },
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.rng.bit_generator.state = state_dict["rng"]
        self._step_count = int(state_dict["step_count"])
        self._last_step = state_dict.get("last_step")
        self._pkpo_scale_ema = state_dict["pkpo_scale_ema"]
        self._plan_queue.clear()
        self._prior_snapshots.clear()
        self._unkeyed_snapshots.clear()
        self._inflight_groups.clear()
        self._inflight_k.fill(0)
        self.consecutive_empty.fill(0)

        saved_beliefs: dict[str, tuple[float, float, float, float, float, int]] = state_dict["beliefs"]
        restored = 0
        for key, vals in saved_beliefs.items():
            idx = self.key_to_idx.get(key)
            if idx is None:
                continue
            (
                self.rho[idx],
                self.alpha[idx],
                self.beta[idx],
                self.total_successes[idx],
                self.mean_tokens[idx],
                self.token_obs[idx],
            ) = vals
            restored += 1
        if dropped := len(saved_beliefs) - restored:
            get_logger().info(f"Dropped belief state of {dropped} task(s) no longer in the taskset")
        for key, cnt in state_dict.get("consecutive_empty", {}).items():
            idx = self.key_to_idx.get(key)
            if idx is not None:
                self.consecutive_empty[idx] = int(cnt)

    def metrics(self) -> dict[str, float]:
        out: dict[str, float] = {
            "mean_rho": float(self.rho.mean()),
            "confirmed_frac": float((self.total_successes > 0.0).mean()),
            "quarantined_frac": float((self.consecutive_empty >= _MAX_CONSECUTIVE_EMPTY_GROUPS).mean()),
        }
        if self._win_groups > 0:
            out["mean_k"] = self._win_k_sum / self._win_groups
            out["k1_frac"] = self._win_k1_groups / self._win_groups
            self._win_groups = 0
            self._win_k_sum = 0
            self._win_k1_groups = 0
        if self._win_weight_cnt > 0:
            out["mean_weight"] = self._win_weight_sum / self._win_weight_cnt
            self._win_weight_sum = 0.0
            self._win_weight_cnt = 0
        return out
