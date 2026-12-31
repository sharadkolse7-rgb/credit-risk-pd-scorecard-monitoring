"""Calibration table/summary tests on hand-built populations.

Aggregate asserts on the synthetic portfolio cannot pin exact values, so
every case here is small enough to check by hand: a perfectly calibrated
population, a uniformly over-predicting one, Wilson interval edges, and
input validation. The committed OOT finding these tests protect: overall
O/E 1.07 with ECE about 1pp, but the band just below the 8% approve
cutoff observed 11.0% bads against 7.5% predicted (O/E 1.46), the only
band whose mean PD falls outside its 95% Wilson interval.
"""
import numpy as np
import pytest

from pd_scorecard.metrics import calibration_summary, calibration_table, wilson_interval


def test_wilson_interval_known_values():
    # 48 bads in 436 (the OOT band below the 8% cutoff): interval must
    # exclude the 7.53% mean PD quoted in docs/calibration.md.
    low, high = wilson_interval(48, 436)
    assert low == pytest.approx(0.0840, abs=5e-4)
    assert high == pytest.approx(0.1429, abs=5e-4)
    assert not low <= 0.0753 <= high


def test_wilson_interval_at_zero_successes_does_not_collapse():
    # Wald would return (0, 0); Wilson gives a usable upper bound.
    low, high = wilson_interval(0, 100)
    assert low == 0.0
    assert 0.03 < high < 0.04
    low, high = wilson_interval(100, 100)
    assert high == 1.0
    assert 0.96 < low < 0.97


def test_wilson_interval_rejects_impossible_counts():
    with pytest.raises(ValueError):
        wilson_interval(5, 4)
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_perfectly_calibrated_population():
    # 100 applicants at PD 0.10 with exactly 10 bads, 100 at PD 0.50
    # with exactly 50 bads: every gap is zero by construction.
    y = [1] * 10 + [0] * 90 + [1] * 50 + [0] * 50
    p = [0.10] * 100 + [0.50] * 100
    table = calibration_table(y, p, bins=2)
    assert list(table.columns[:4]) == ["band", "n", "mean_pd", "bad_rate"]
    assert table.oe_ratio.tolist() == pytest.approx([1.0, 1.0])
    assert table.calibration_error.abs().max() == pytest.approx(0.0)
    assert table.mean_pd_in_ci.all()
    summary = calibration_summary(y, p, bins=2)
    assert summary["oe_ratio"] == 1.0
    assert summary["ece"] == 0.0 and summary["mce"] == 0.0
    assert summary["expected_bads"] == 60.0 and summary["observed_bads"] == 60
    assert summary["bands_mean_pd_outside_ci"] == 0


def test_uniform_overprediction_is_visible_in_oe_and_ece():
    # PD 0.20 for everyone, only 10% default: O/E 0.5, ECE = MCE = 0.10.
    y = [1] * 10 + [0] * 90
    p = [0.20] * 100
    summary = calibration_summary(y, p, bins=1)
    assert summary["oe_ratio"] == 0.5
    assert summary["ece"] == pytest.approx(0.10)
    assert summary["mce"] == pytest.approx(0.10)
    # Brier by hand: (10*(0.8)^2 + 90*(0.2)^2)/100 = 0.10.
    assert summary["brier"] == pytest.approx(0.10)


def test_expected_and_observed_bads_reconcile_with_totals():
    rng = np.random.default_rng(7)
    p = rng.beta(2, 20, size=5000)
    y = (rng.random(5000) < p).astype(int)
    table = calibration_table(y, p, bins=10)
    assert table.n.sum() == 5000
    assert table.observed_bads.sum() == y.sum()
    assert table.expected_bads.sum() == pytest.approx(p.sum())
    assert (table.bad_rate_ci_low <= table.bad_rate).all()
    assert (table.bad_rate <= table.bad_rate_ci_high).all()


def test_zero_pd_band_reports_nan_oe_not_inf():
    table = calibration_table([0, 0, 1, 0], [0.0, 0.0, 0.9, 0.9], bins=2)
    assert np.isnan(table.oe_ratio.iloc[0])
    summary = calibration_summary([0, 0], [0.0, 0.0], bins=1)
    assert summary["oe_ratio"] is None


@pytest.mark.parametrize("y,p", [
    ([], []),                    # empty
    ([0, 1], [0.1]),             # length mismatch
    ([0, 2], [0.1, 0.2]),        # non-binary outcome
    ([0, 1], [0.1, 1.2]),        # PD above 1 (e.g. a percentage)
    ([0, 1], [0.1, float("nan")]),
])
def test_invalid_inputs_raise(y, p):
    with pytest.raises(ValueError):
        calibration_table(y, p)


def test_invalid_bins_raise():
    with pytest.raises(ValueError):
        calibration_table([0, 1], [0.1, 0.2], bins=0)
