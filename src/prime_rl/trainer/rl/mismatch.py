from __future__ import annotations

import json
import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field

BASELINE_MIN_WARMUP_STEPS = 10
"""Minimum initial steps skipped before sampling the mismatch baseline."""

BASELINE_WINDOW = 20
"""Post-warmup steps collected before freezing each signal's median baseline."""

MIN_BASELINE = 1e-4
"""Floor on frozen baselines so near-zero floors do not blow up relative ratios."""


def _extract_signals(tensor_metrics: Mapping[str, float]) -> dict[str, float]:
    signals: dict[str, float] = {}
    if (log_mean := tensor_metrics.get("log_importance_ratio/all/mean")) is not None and math.isfinite(log_mean):
        # Negated signed mean of log(pi_train / mu_inf) = E_{mu_inf}[log(mu_inf / pi_train)] (forward KL).
        signals["fwd_kl"] = max(0.0, -log_mean)
    if (
        (log_std := tensor_metrics.get("log_importance_ratio/all/std")) is not None
        and math.isfinite(log_std)
        and log_std >= 0.0
    ):
        signals["log_std"] = log_std
    if (
        (s0_kl := tensor_metrics.get("mismatch_kl_by_staleness/0/mean")) is not None
        and math.isfinite(s0_kl)
        and s0_kl >= 0.0
    ):
        signals["s0_kl"] = s0_kl
    return signals


@dataclass
class MismatchBaseline:
    """Self-normalizing early-step baseline for train-rollout mismatch signals.

    Collects ``window`` post-warmup observations of each signal, freezes their median,
    and reports ``mismatch_rel/{fwd_kl,log_std,s0_kl}`` relative to that run-specific floor.
    """

    start_step: int = BASELINE_MIN_WARMUP_STEPS + 1
    window: int = BASELINE_WINDOW
    baselines: dict[str, float] = field(default_factory=dict)
    samples: dict[str, list[float]] = field(default_factory=dict)

    @classmethod
    def for_warmup(cls, warmup_steps: int, *, window: int = BASELINE_WINDOW) -> MismatchBaseline:
        return cls(start_step=max(BASELINE_MIN_WARMUP_STEPS, max(0, warmup_steps)) + 1, window=window)

    @classmethod
    def from_json(cls, raw: str, *, warmup_steps: int, window: int = BASELINE_WINDOW) -> MismatchBaseline:
        tracker = cls.for_warmup(warmup_steps, window=window)
        if not raw:
            return tracker
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return tracker
        if not isinstance(data, dict):
            return tracker
        raw_baselines = data.get("baselines")
        if isinstance(raw_baselines, dict):
            tracker.baselines = {
                k: float(v)
                for k, v in raw_baselines.items()
                if isinstance(k, str) and isinstance(v, int | float) and math.isfinite(v) and v > 0.0
            }
        raw_samples = data.get("samples")
        if isinstance(raw_samples, dict):
            tracker.samples = {
                k: [float(x) for x in vals if isinstance(x, int | float) and math.isfinite(x) and x >= 0.0]
                for k, vals in raw_samples.items()
                if isinstance(k, str) and isinstance(vals, list) and k not in tracker.baselines
            }
        return tracker

    def to_json(self) -> str:
        if not self.baselines and not self.samples:
            return ""
        return json.dumps({"baselines": self.baselines, "samples": self.samples}, separators=(",", ":"))

    def update(self, step: int, tensor_metrics: Mapping[str, float]) -> dict[str, float]:
        derived: dict[str, float] = {}
        for name, value in _extract_signals(tensor_metrics).items():
            if name in self.baselines:
                derived[f"mismatch_rel/{name}"] = value / max(self.baselines[name], MIN_BASELINE)
                continue
            if step < self.start_step:
                continue
            bucket = self.samples.setdefault(name, [])
            bucket.append(value)
            if len(bucket) >= self.window:
                baseline = max(float(statistics.median(bucket)), MIN_BASELINE)
                self.baselines[name] = baseline
                self.samples.pop(name, None)
                derived[f"mismatch_rel/{name}"] = value / baseline
        return derived
