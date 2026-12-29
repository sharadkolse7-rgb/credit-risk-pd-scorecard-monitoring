"""Cutoff-policy boundary tests (Day 3 of the improvement plan).

Hand-built applicants, so every expected number can be checked by hand.
Aggregate tests on the synthetic portfolio cannot hit an exact cutoff, and
snapshot approval rates would prove nothing about the rule itself.

Two different policy calculations live in this repo, on purpose:

* ``metrics.cutoff_table(y, p)`` assumes the outcome ``y`` is observed for
  everyone passed in. It is valid on booked accounts only.
* The pipeline's OOT policy table (``results/cutoff_policy_oot.csv``) uses
  all applicants for the approval rate but only booked accounts for the
  accepted bad rate, because rejected applicants have no observed outcome
  (``default_12m`` is NaN for them). Feeding all applicants to
  ``cutoff_table`` would silently treat unobserved outcomes as data.

Decision bands in ``scoring.decision_band`` are inclusive at both edges:
PD exactly 0.08 approves, PD exactly 0.15 goes to manual review.
"""
import pytest

from pd_scorecard.metrics import cutoff_table
from pd_scorecard.scoring import (
    APPROVE_MAX_PD,
    MANUAL_REVIEW_MAX_PD,
    decision_band,
)

# Six applicants, three of them bad. PDs sit exactly on the policy edges
# (0.08 approve limit, 0.15 manual-review limit) on purpose.
Y = [0, 0, 1, 0, 1, 1]
P = [0.02, 0.05, 0.08, 0.10, 0.15, 0.30]


def row_at(table, cutoff):
    rows = table[table.pd_cutoff == cutoff]
    assert len(rows) == 1
    return rows.iloc[0]


def test_cutoff_is_inclusive_applicant_exactly_at_cutoff_is_accepted():
    # At 0.08 the bad applicant with PD exactly 0.08 is accepted:
    # 3 of 6 accepted, 1 of those 3 bad, 2 of 3 bads rejected.
    row = row_at(cutoff_table(Y, P, cutoffs=(0.08,)), 0.08)
    assert row.approval_rate == 0.5
    assert row.accepted_bad_rate == pytest.approx(1 / 3, abs=1e-4)
    assert row.bad_capture_rejected_pct == pytest.approx(200 / 3, abs=0.01)


def test_just_below_the_edge_excludes_the_edge_applicant():
    # At 0.079 only the two good applicants below it are accepted, so
    # every bad is captured in the rejected group.
    row = row_at(cutoff_table(Y, P, cutoffs=(0.079,)), 0.079)
    assert row.approval_rate == pytest.approx(2 / 6, abs=1e-4)
    assert row.accepted_bad_rate == 0.0
    assert row.bad_capture_rejected_pct == 100.0


def test_cutoff_accepting_everyone_captures_no_bads():
    row = row_at(cutoff_table(Y, P, cutoffs=(0.30,)), 0.30)
    assert row.approval_rate == 1.0
    assert row.accepted_bad_rate == 0.5
    assert row.bad_capture_rejected_pct == 0.0


def test_cutoff_accepting_nobody_reports_zero_not_nan():
    # Convention pinned here: with nobody accepted, accepted_bad_rate is
    # reported as 0 rather than NaN. Readers must check approval_rate
    # before quoting it - 0% bad rate at 0% approval means "no data".
    row = row_at(cutoff_table(Y, P, cutoffs=(0.01,)), 0.01)
    assert row.approval_rate == 0.0
    assert row.accepted_bad_rate == 0.0
    assert row.bad_capture_rejected_pct == 100.0


def test_no_bads_in_population_does_not_divide_by_zero():
    row = row_at(cutoff_table([0, 0, 0], [0.02, 0.20, 0.40],
                               cutoffs=(0.10,)), 0.10)
    assert row.approval_rate == pytest.approx(1 / 3, abs=1e-4)
    assert row.accepted_bad_rate == 0.0
    assert row.bad_capture_rejected_pct == 0.0


def test_all_bad_population():
    row = row_at(cutoff_table([1, 1], [0.02, 0.20], cutoffs=(0.10,)), 0.10)
    assert row.approval_rate == 0.5
    assert row.accepted_bad_rate == 1.0
    assert row.bad_capture_rejected_pct == 50.0


def test_approval_rises_and_capture_falls_as_cutoff_loosens():
    table = cutoff_table(Y, P)  # default cutoffs, already ascending
    assert table.approval_rate.is_monotonic_increasing
    assert table.bad_capture_rejected_pct.is_monotonic_decreasing


def test_default_cutoffs_match_pipeline_policy_grid():
    # The pipeline writes cutoff_policy_oot.csv on this same grid; if one
    # changes without the other, dashboard and metrics stop agreeing.
    table = cutoff_table(Y, P)
    assert list(table.pd_cutoff) == [0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]


def test_custom_cutoffs_keep_the_order_given():
    table = cutoff_table(Y, P, cutoffs=(0.30, 0.03))
    assert list(table.pd_cutoff) == [0.30, 0.03]


@pytest.mark.parametrize("pd_value,expected", [
    (0.0, "approve"),
    (0.08, "approve"),            # approve edge is inclusive
    (0.080001, "manual_review"),  # just above it is not an approval
    (0.15, "manual_review"),      # manual-review edge is inclusive
    (0.150001, "decline"),
    (1.0, "decline"),
])
def test_decision_band_boundaries(pd_value, expected):
    assert decision_band(pd_value) == expected


def test_decision_band_edges_are_on_the_policy_grid():
    # Both band edges must be points the cutoff table actually evaluates,
    # otherwise the quoted approval/bad-rate trade-off at the operating
    # cutoff would be interpolated, not measured.
    assert APPROVE_MAX_PD == 0.08
    assert MANUAL_REVIEW_MAX_PD == 0.15
    grid = list(cutoff_table(Y, P).pd_cutoff)
    assert APPROVE_MAX_PD in grid
    assert MANUAL_REVIEW_MAX_PD in grid
