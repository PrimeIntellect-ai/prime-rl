import httpx
import pytest

from prime_rl.orchestrator.inference_metrics import (
    EngineSample,
    EngineSnapshot,
    HistogramSnapshot,
    InferenceMetricsCollector,
    TimedSnapshot,
    bucket_deltas,
    counter_delta,
    engine_values,
    histogram_sum_delta,
    ratio_deltas,
)


def test_new_metric_series_require_their_own_interval_baseline():
    collector = InferenceMetricsCollector([httpx.AsyncClient(base_url="http://localhost:8000")])
    snapshot = EngineSnapshot(
        counters={"generation_tokens_total": 1000},
        histograms={"request_latency": HistogramSnapshot(sum=500, count=100, buckets={1.0: 20, float("inf"): 100})},
    )
    sample = EngineSample(collector.endpoints[0], "0", 10.0, snapshot)
    previous = TimedSnapshot(5.0, EngineSnapshot())

    values = engine_values(sample, previous)
    assert values == {"generation_tokens_total": 1000, "request_latency_sum": 500, "request_latency_count": 100}
    assert bucket_deltas(sample, previous) == {}
    assert counter_delta(sample, previous, ("generation_tokens_total",)) == 0
    assert histogram_sum_delta(sample, previous, "request_latency") == 0
    partial = TimedSnapshot(
        5.0,
        EngineSnapshot(histograms={"request_latency": HistogramSnapshot(sum=490, count=99, buckets={1.0: 19})}),
    )
    assert bucket_deltas(sample, partial) == {}

    after = EngineSample(
        collector.endpoints[0],
        "0",
        15.0,
        EngineSnapshot(
            counters={"generation_tokens_total": 1010},
            histograms={"request_latency": HistogramSnapshot(sum=504, count=102, buckets={1.0: 21, float("inf"): 102})},
        ),
    )
    baseline = TimedSnapshot(sample.timestamp, snapshot)
    values = engine_values(after, baseline)
    assert values["generation_tokens_total:rate"] == 2
    assert values["request_latency:rate"] == pytest.approx(0.4)
    assert values["request_latency:mean"] == 2
    assert bucket_deltas(after, baseline) == {"request_latency": {1.0: 1, float("inf"): 2}}
    assert counter_delta(after, baseline, ("generation_tokens_total",)) == 10
    assert histogram_sum_delta(after, baseline, "request_latency") == 4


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
