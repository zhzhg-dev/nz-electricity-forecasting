"""Tolerance changes only the matching rule, not the issued pulse sequence."""
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, boundary
from src.v8 import qmetrics
from src.v9 import metrics, timing


def test_earliest_start_first_nearest_pulse_no_reuse():
    t = pd.date_range(boundary("2025-04-06"), periods=9, freq=SLOT)
    y = np.array([0., 0., 1., 1., 0., 1., 0., 0., 0.])
    sent = np.array([True, True, False, False, True, False, False, False, False])
    hits, row = timing._match(t, y, sent, 60)
    assert np.flatnonzero(hits).tolist() == [2, 5]
    assert row["early_30"] == 2 and row["early_60"] == 0
    assert row["confirmed_unmatched"] == 1 and row["ambiguous"] == 0
    np.testing.assert_array_equal(hits, metrics._loose(t, y == 1, sent))
    np.testing.assert_array_equal(np.flatnonzero(sent), [0, 1, 4])


def test_unmatched_requires_fully_observed_window():
    t = pd.date_range(boundary("2026-05-01"), periods=10, freq=SLOT)
    y = np.array([0., 0., np.nan, 0., 0., 0., np.nan, 1., 0., 0.])
    sent = np.array([True, False, False, True, False, False, True, False, True, False])
    _, now = timing._match(t, y, sent, 0)
    assert (now["unmatched"], now["ambiguous"], now["confirmed_unmatched"]) == (4, 1, 3)
    _, half = timing._match(t, y, sent, 30)
    assert half["unknown_alerts"] == half["early_30"] == 1
    assert half["ambiguous"] == 0 and half["confirmed_unmatched"] == 3
    _, hour = timing._match(t, y, sent, 60)
    # First pulse: missing outcome at +60; last pulse: censored at +60.
    assert hour["matched"] == 1 and hour["unmatched"] == 3
    assert hour["ambiguous"] == 2 and hour["confirmed_unmatched"] == 1


def test_yearly_pairs_include_month_seams_and_zero_event_dates():
    issue = qmetrics._schedule()
    frame = pd.DataFrame(dict(target_utc=issue+12*SLOT, label=0., fitted=True,
                              raw=.1, edge=.1, linear=.1, tree=.1), index=issue)
    for model in metrics.MODELS:
        frame[model + "_alert"] = False
    year_end = boundary("2025-12-01") - 13*SLOT
    first = boundary("2026-01-01")
    june = boundary("2026-06-01") - 12*SLOT
    frame.loc[[first, june], "label"] = 1.
    frame.loc[first, "baseline_alert"] = True
    frame.loc[[year_end, june-2*SLOT], "raw_alert"] = True
    rows = timing.evaluate(frame).set_index(["year", "model", "window_min"])
    assert len(rows) == 30
    assert rows.loc[(2025, "raw", 60), "ambiguous"] == 1
    assert rows.loc[(2025, "raw", 0), "confirmed_unmatched"] == 1
    assert np.isnan(rows.loc[(2025, "raw", 60), "recall"])
    assert rows.loc[(2025, "raw", 60), "recall_valid_7d"] == 0
    assert rows.loc[(2026, "raw", 30), "matched"] == 0
    assert rows.loc[(2026, "raw", 0), "recall_delta"] == -.5
    r = rows.loc[(2026, "raw", 60)]
    assert r.matched == r.early_60 == r.missed == r.recovered == r.lost == 1
    assert r.recall == .5 and r.recall_delta == 0.
    for span in (7, 14):
        assert 0 < r[f"recall_valid_{span}d"] < 5000
    assert (rows.alerts == rows.matched + rows.unmatched).all()
    assert (rows.unmatched == rows.ambiguous + rows.confirmed_unmatched).all()
    assert (rows.matched == rows.at_0 + rows.early_30 + rows.early_60).all()
