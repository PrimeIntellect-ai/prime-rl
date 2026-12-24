import math

import pytest

from prime_rl.trainer.rl.mismatch import MIN_BASELINE, MismatchBaseline


def test_mismatch_baseline_skips_warmup_freezes_median_and_reports_ratios():
    tracker = MismatchBaseline.for_warmup(warmup_steps=5, window=4)
    assert tracker.start_step == 11  # max(10, 5) + 1

    # Warmup steps are ignored.
    for step in range(1, 11):
        assert tracker.update(step, {"log_importance_ratio/all/mean": -0.5, "log_importance_ratio/all/std": 1.0}) == {}
    assert tracker.to_json() == ""

    # Collect 4 post-warmup steps (11..14) with an outlier on step 12; median should ignore the outlier.
    obs = [
        {
            "log_importance_ratio/all/mean": -0.010,
            "log_importance_ratio/all/std": 0.10,
            "mismatch_kl_by_staleness/0/mean": 0.004,
        },
        {
            "log_importance_ratio/all/mean": -0.100,
            "log_importance_ratio/all/std": 0.90,
            "mismatch_kl_by_staleness/0/mean": 0.006,
        },
        {"log_importance_ratio/all/mean": -0.012, "log_importance_ratio/all/std": 0.12},  # no s=0 tokens on this step
        {
            "log_importance_ratio/all/mean": -0.014,
            "log_importance_ratio/all/std": 0.14,
            "mismatch_kl_by_staleness/0/mean": 0.008,
        },
    ]
    for step, m in zip(range(11, 14), obs[:3], strict=True):
        assert tracker.update(step, m) == {}

    # Step 14 freezes fwd_kl (median([0.010, 0.012, 0.014, 0.100]) = 0.013) and log_std (median = 0.13);
    # s0_kl only has 3 samples so far.
    out = tracker.update(14, obs[3])
    assert out["mismatch_rel/fwd_kl"] == pytest.approx(0.014 / 0.013)
    assert out["mismatch_rel/log_std"] == pytest.approx(0.14 / 0.13)
    assert "mismatch_rel/s0_kl" not in out

    # Step 15 completes s0_kl's 4th sample (median([0.004, 0.006, 0.008, 0.010]) = 0.007) and checks spike.
    out = tracker.update(
        15,
        {
            "log_importance_ratio/all/mean": -0.039,
            "log_importance_ratio/all/std": 0.26,
            "mismatch_kl_by_staleness/0/mean": 0.010,
        },
    )
    assert out["mismatch_rel/fwd_kl"] == pytest.approx(3.0)
    assert out["mismatch_rel/log_std"] == pytest.approx(2.0)
    assert out["mismatch_rel/s0_kl"] == pytest.approx(0.010 / 0.007)
    assert tracker.samples == {}


def test_mismatch_baseline_json_roundtrip_mid_window_and_frozen():
    tracker = MismatchBaseline.for_warmup(warmup_steps=15, window=3)
    assert tracker.start_step == 16

    tracker.update(16, {"log_importance_ratio/all/mean": -0.02, "log_importance_ratio/all/std": 0.10})
    tracker.update(17, {"log_importance_ratio/all/mean": -0.04, "log_importance_ratio/all/std": 0.20})
    raw = tracker.to_json()

    # Resume mid-window: step 18 finishes the 3-step median [0.02, 0.04, 0.06] -> 0.04.
    resumed = MismatchBaseline.from_json(raw, warmup_steps=15, window=3)
    out = resumed.update(18, {"log_importance_ratio/all/mean": -0.06, "log_importance_ratio/all/std": 0.30})
    assert out["mismatch_rel/fwd_kl"] == pytest.approx(0.06 / 0.04)
    assert out["mismatch_rel/log_std"] == pytest.approx(0.30 / 0.20)

    # Resume after freeze preserves original anchor even when resumed policy is drifting.
    frozen = MismatchBaseline.from_json(resumed.to_json(), warmup_steps=15, window=3)
    out2 = frozen.update(50, {"log_importance_ratio/all/mean": -0.12, "log_importance_ratio/all/std": 0.40})
    assert out2["mismatch_rel/fwd_kl"] == pytest.approx(3.0)
    assert out2["mismatch_rel/log_std"] == pytest.approx(2.0)


def test_mismatch_baseline_clamps_floor_and_ignores_non_finite():
    tracker = MismatchBaseline.for_warmup(warmup_steps=0, window=2)
    tracker.update(11, {"log_importance_ratio/all/mean": 0.005, "log_importance_ratio/all/std": math.nan})
    out = tracker.update(12, {"log_importance_ratio/all/mean": 0.0, "log_importance_ratio/all/std": 0.0})
    assert tracker.baselines["fwd_kl"] == pytest.approx(MIN_BASELINE)
    assert out["mismatch_rel/fwd_kl"] == pytest.approx(0.0)
    assert "mismatch_rel/log_std" not in out

    # Malformed checkpoint payload degrades cleanly to a fresh tracker.
    fresh = MismatchBaseline.from_json("{not json", warmup_steps=0, window=2)
    assert fresh.baselines == {}
    assert fresh.samples == {}
