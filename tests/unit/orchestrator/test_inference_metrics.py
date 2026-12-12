import httpx
import pytest

from prime_rl.orchestrator.inference_metrics import (
    EngineSample,
    EngineSnapshot,
    HistogramSnapshot,
    InferenceMetricsCollector,
    TimedSnapshot,
    engine_values,
    parse_prometheus_text,
    ratio_deltas,
)


def test_reappearing_counter_needs_a_new_baseline():
    collector = InferenceMetricsCollector([httpx.AsyncClient(base_url="http://localhost:8000")])

    def scrape(timestamp, value):
        text = (
            "# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting 0\n"
            f"# TYPE vllm:generation_tokens_total counter\nvllm:generation_tokens_total {value}\n"
        )
        return EngineSample(collector.endpoints[0], "0", timestamp, parse_prometheus_text(text)["0"])

    missing = scrape(5, "NaN")
    current = scrape(10, 10000)
    collector.previous[current.key] = TimedSnapshot(missing.timestamp, missing.snapshot)
    values = engine_values(current, collector.previous[current.key])
    assert values["generation_tokens_total"] == 10000
    assert "generation_tokens_total:rate" not in values
    assert collector.build_load_sample(current).generation_tokens_delta == 0

    collector.previous[current.key] = TimedSnapshot(current.timestamp, current.snapshot)
    following = scrape(15, 10050)
    assert engine_values(following, collector.previous[current.key])["generation_tokens_total:rate"] == 10
    assert collector.build_load_sample(following).generation_tokens_delta == 50


def test_first_histogram_after_gap_has_no_interval_statistics():
    collector = InferenceMetricsCollector([httpx.AsyncClient(base_url="http://localhost:8000")])
    name = "e2e_request_latency_seconds"
    histogram = HistogramSnapshot(sum=20, count=10, buckets={2.0: 10, float("inf"): 10})
    sample = EngineSample(collector.endpoints[0], "0", 10, EngineSnapshot(histograms={name: histogram}))
    collector.previous[sample.key] = TimedSnapshot(5, EngineSnapshot())
    metrics = collector.build_metrics([sample])
    assert metrics[f"inference/server0.0/{name}_count"] == 10
    assert f"inference/server0.0/{name}:mean" not in metrics
    assert f"inference/server0.0/{name}:rate" not in metrics
    assert f"inference/agg/{name}/p50" not in metrics
    assert collector.build_load_sample(sample).latency_delta == 0

    prior = HistogramSnapshot(sum=8, count=4, buckets={float("inf"): 4})
    collector.previous[sample.key] = TimedSnapshot(5, EngineSnapshot(histograms={name: prior}))
    metrics = collector.build_metrics([sample])
    assert metrics[f"inference/server0.0/{name}:mean"] == 2
    assert f"inference/agg/{name}/p50" not in metrics
    assert collector.build_load_sample(sample).latency_delta == 12

    prior.buckets[2.0] = 4
    assert collector.build_metrics([sample])[f"inference/agg/{name}/p50"] == 1


def test_speculative_ratios_pool_counts_and_skip_resets():
    collector = InferenceMetricsCollector([httpx.AsyncClient(base_url="http://localhost:8000")])
    endpoint = collector.endpoints[0]
    names = (
        "spec_decode_num_accepted_tokens_total",
        "spec_decode_num_draft_tokens_total",
        "spec_decode_num_drafts_total",
    )
    samples = []
    for engine, counts in enumerate(((140, 200, 100), (190, 400, 200), (90, 200, 200))):
        sample = EngineSample(endpoint, str(engine), 10.0, EngineSnapshot(counters=dict(zip(names, counts))))
        collector.previous[sample.key] = TimedSnapshot(5.0, EngineSnapshot(counters=dict.fromkeys(names, 100)))
        samples.append(sample)
    metrics = collector.build_metrics(samples)
    assert metrics["inference/agg/spec_decode_acceptance_rate/pooled"] == pytest.approx(130 / 400)
    assert metrics["inference/agg/spec_decode_acceptance_length/pooled"] == pytest.approx(1 + 90 / 100)
    assert metrics["inference/server0.0/spec_decode_acceptance_rate"] == pytest.approx(0.4)
    assert "inference/server0.0/spec_decode_acceptance_length" not in metrics
    assert "inference/server0.2/spec_decode_acceptance_rate" not in metrics


@pytest.mark.parametrize("previous_counts", [None, {}, {"spec_decode_num_drafts_total": 10}])
def test_speculative_ratios_require_two_complete_scrapes(previous_counts):
    collector = InferenceMetricsCollector([httpx.AsyncClient(base_url="http://localhost:8000")])
    snapshot = EngineSnapshot(
        counters={"spec_decode_num_drafts_total": 20, "spec_decode_num_accepted_tokens_total": 40}
    )
    sample = EngineSample(collector.endpoints[0], "0", 10.0, snapshot)
    previous = TimedSnapshot(5.0, EngineSnapshot(counters=previous_counts)) if previous_counts is not None else None
    assert ratio_deltas(sample, previous) == {}
    assert "spec_decode_acceptance_length" not in engine_values(sample, previous)


def test_speculative_zero_acceptance_includes_bonus_token():
    collector = InferenceMetricsCollector([httpx.AsyncClient(base_url="http://localhost:8000")])
    snapshot = EngineSnapshot(counters={"spec_decode_num_drafts": 10, "spec_decode_num_accepted_tokens": 0})
    sample = EngineSample(collector.endpoints[0], "0", 10.0, snapshot)
    previous = TimedSnapshot(5.0, EngineSnapshot(counters=dict.fromkeys(snapshot.counters, 0)))
    assert engine_values(sample, previous)["spec_decode_acceptance_length"] == 1.0
