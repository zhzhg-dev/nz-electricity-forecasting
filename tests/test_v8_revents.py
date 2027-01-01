"""Synthetic slot-level counterexamples for H4. No demand or weather files."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, ZONE, boundary
from src.v8 import revents


def _frame(y, probabilities):
    first = boundary("2026-01-01")-14*SLOT
    issue = pd.date_range(first, periods=len(y), freq=SLOT, name="issue_utc")
    return pd.DataFrame(dict(target_utc=issue+12*SLOT, actual_mw=y,
                             previous_mw=[1200., *y[:-1]], R0=probabilities), index=issue)


def test_keep_alerts_across_missing_truth_and_match_before_month_slice():
    frame = _frame([np.nan, 1500., 1836., 1900.], [.1, .2, .3, .4])
    m = revents.mark(frame, "R0", .2)
    assert m.index.equals(frame.index)
    assert m.new_alert.tolist() == [False, True, False, False]
    assert m.caught.tolist() == [False, False, True, False]
    assert not m.exact.any() and m.loose.sum() == 1
    month = pd.DatetimeIndex(frame.target_utc).tz_convert(ZONE).month == 1
    row = revents.summary(m, month)
    assert row["starts"] == row["caught"] == row["loose"] == 1
    assert row["mean_lead_hours"] == 6.5 and row["mean_offset_minutes"] == -30
    assert row["false"] == 0 and m.false.sum() == 1


def test_nearest_match_once_and_loss_by_slot():
    frame = _frame([1400., 1400., 1400., 1836., 1500., 1900., 1900.],
                   [0., .2, 0., .2, .2, 0., 0.])
    m = revents.mark(frame, "R0", .2)
    # At index 3 choose 3 instead of 1; index 5 may not reuse 3.
    assert np.flatnonzero(m.loose).tolist() == [3]
    row = revents.summary(m, np.ones(len(frame), bool))
    assert row["starts"] == 2 and row["exact"] == row["caught"] == 1
    assert row["mean_lead_hours"] == 6 and row["mean_offset_minutes"] == 0
    assert row["missed"] == row["false"] == 2 and row["loss_4to1"] == 10


def test_loose_boundary_and_no_prior_state():
    frame = _frame([1500., 1500., 1500., 1900.], [0., .2, 0., 0.])
    m = revents.mark(frame, "R0", .2)
    assert m.loose.iloc[3] and not m.caught.iloc[3]
    assert m.lead_hours.iloc[3] == 7 and m.offset_minutes.iloc[3] == -60
    gap = frame.drop(index=frame.index[2]).copy()
    gap.loc[gap.index[-1], "R0"] = .2
    m = revents.mark(gap, "R0", .2)
    assert m.caught.iloc[-1] and m.unknown_alert.iloc[-1]
    assert not m.loose.any() and not m.exact.any()


def test_unknown_truth_and_probability_are_not_negative_examples():
    frame = _frame([np.nan, 1900., 1500., 1836.], [.2, .2, np.nan, .2])
    m = revents.mark(frame, "R0", .2)
    assert m.unknown_start.tolist() == [False, True, False, False]
    assert m.unknown_alert.tolist() == [True, False, False, True]
    assert not m.new_alert.any() and not m.false.any()
    assert m.start.sum() == 1 and m.high.sum() == 2
    row = revents.summary(m, np.zeros(len(frame), bool))
    assert row["loss_4to1"] == 0 and np.isnan(row["mean_lead_hours"])
    with pytest.raises(ValueError, match="positional"):
        revents.summary(m, np.array([True]))


def test_invalid_issue_keys_or_probabilities():
    frame = _frame([1700., 1800.], [.1, .2])
    for bad in (frame.iloc[::-1], frame.iloc[[0, 0]], frame.assign(target_utc=frame.index)):
        with pytest.raises(ValueError, match="UTC"):
            revents.mark(bad, "R0", .2)
    with pytest.raises(ValueError, match="probability"):
        revents.mark(frame.assign(R0=1.1), "R0", .2)
