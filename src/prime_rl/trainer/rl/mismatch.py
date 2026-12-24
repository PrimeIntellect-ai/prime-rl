from __future__ import annotations

import json
import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field

MIN_WARMUP_STEPS = 10
BASELINE_WINDOW = 20
MIN_BASELINE = 1e-4


@dataclass
class MismatchBaseline:
    """Freezes a post-warmup median floor per mismatch signal and reports drift ratios."""

    start_step: int = MIN_WARMUP_STEPS + 1
    window: int = BASELINE_WINDOW
    baselines: dict[str, float] = field(default_factory=dict)
    samples: dict[str, list[float]] = field(default_factory=dict)

    @classmethod
    def from_json(cls, raw: str, *, warmup_steps: int = 0) -> MismatchBaseline:
        tracker = cls(start_step=max(MIN_WARMUP_STEPS, max(0, warmup_steps)) + 1)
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
        signals: dict[str, float] = {}
        if (log_mean := tensor_metrics.get("log_importance_ratio/all/mean")) is not None and math.isfinite(log_mean):
            signals["kl"] = max(0.0, -log_mean)
        for name, key in (
            ("std", "log_importance_ratio/all/std"),
            ("on_policy_kl", "mismatch_kl_by_staleness/0/mean"),
        ):
            if (val := tensor_metrics.get(key)) is not None and math.isfinite(val) and val >= 0.0:
                signals[name] = val

        derived: dict[str, float] = {}
        for name, value in signals.items():
            if name in self.baselines:
                derived[f"mismatch_drift/{name}"] = value / max(self.baselines[name], MIN_BASELINE)
            elif step >= self.start_step:
                bucket = self.samples.setdefault(name, [])
                bucket.append(value)
                if len(bucket) >= self.window:
                    baseline = max(float(statistics.median(bucket)), MIN_BASELINE)
                    self.baselines[name] = baseline
                    self.samples.pop(name, None)
                    derived[f"mismatch_drift/{name}"] = value / baseline
        return derived
