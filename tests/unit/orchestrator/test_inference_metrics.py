import pytest

from prime_rl.orchestrator.inference_metrics import (
    EngineSample,
    EngineSnapshot,
    InferenceMetricsCollector,
    TimedSnapshot,
    build_metrics_endpoints,
    engine_values,
    ratio_deltas,
)


def one_engine_collector() -> InferenceMetricsCollector:
    collector = InferenceMetricsCollector(admin_plane=None)
    collector.bind_endpoints([{"url": "http://localhost:8100", "role": "worker"}])
    return collector


def test_speculative_ratios_pool_counts_and_skip_resets():
    collector = one_engine_collector()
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
    collector = one_engine_collector()
    snapshot = EngineSnapshot(
        counters={"spec_decode_num_drafts_total": 20, "spec_decode_num_accepted_tokens_total": 40}
    )
    sample = EngineSample(collector.endpoints[0], "0", 10.0, snapshot)
    previous = TimedSnapshot(5.0, EngineSnapshot(counters=previous_counts)) if previous_counts is not None else None
    assert ratio_deltas(sample, previous) == {}
    assert "spec_decode_acceptance_length" not in engine_values(sample, previous)


def test_speculative_zero_acceptance_includes_bonus_token():
    collector = one_engine_collector()
    snapshot = EngineSnapshot(counters={"spec_decode_num_drafts": 10, "spec_decode_num_accepted_tokens": 0})
    sample = EngineSample(collector.endpoints[0], "0", 10.0, snapshot)
    previous = TimedSnapshot(5.0, EngineSnapshot(counters=dict.fromkeys(snapshot.counters, 0)))
    assert engine_values(sample, previous)["spec_decode_acceptance_length"] == 1.0


def test_ranks_on_one_host_are_one_group_unless_one_address_stands_for_a_fleet():
    urls = ["http://10.0.0.1:8100", "http://10.0.0.1:8101", "http://[fd00::2]:8100"]
    engines = [{"url": url, "role": "decode"} for url in urls] + [{"url": urls[0], "role": "prefill"}]
    groups = [endpoint.group for endpoint in build_metrics_endpoints(engines)]
    assert groups == ["decode@10.0.0.1", "decode@10.0.0.1", "decode@fd00::2", "prefill@10.0.0.1"]
    (fleet,) = build_metrics_endpoints([{"url": urls[0], "role": "server", "direct": True}])
    assert fleet.group is None
