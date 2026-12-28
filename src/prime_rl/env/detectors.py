"""Trace detectors: callables a source's config names (``DetectorConfig``), which its env workers
run on each finished trace. A detector's result is the trace's metric ``detector/<name>``, so the
orchestrator reports it per env and agent like the env's own metrics."""

from collections.abc import Callable
from functools import partial

import verifiers.v1 as vf

from prime_rl.configs.components.orchestrator.sources import DetectorConfig
from prime_rl.utils.utils import import_object

Detector = Callable[[vf.Trace], float]


def build_detectors(configs: list[DetectorConfig]) -> dict[str, Detector]:
    """Each detector, its kwargs bound, by the trace metric it records."""
    return {
        f"detector/{config.resolved_name}": partial(import_object(config.import_path), **config.kwargs)
        for config in configs
    }


def detect(detectors: dict[str, Detector], traces: list[vf.Trace]) -> list[dict[str, float]]:
    """Each trace's detector metrics."""
    return [{name: float(detector(trace)) for name, detector in detectors.items()} for trace in traces]
