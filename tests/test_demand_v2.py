"""Regression tests for v2 issue-time history, UTC continuity and interval scoring."""

import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, calibration_quantile, features, interval_metrics, load_demand


@pytest.mark.parametrize("steps", [1, 2, 12, 48])
def test_edits_at_and_after_issue_cannot_change_features(steps):
    index = pd.date_range("2025-03-01", periods=2100, freq="30min", tz="UTC")
    demand = pd.Series(900 + np.arange(len(index)) % 71, index=index, dtype=float)
    issue = pd.Timestamp("2025-04-05T14:00Z")  # NZ local 02:00 occurs twice, UTC stays unique.
    x, target, fallback = features(demand, steps)
    changed = demand.copy()
    changed.loc[issue:] += 5000
    x2, target2, _ = features(changed, steps)
    pd.testing.assert_series_equal(x.loc[issue], x2.loc[issue])
    assert target.loc[issue] == demand.loc[issue + steps * SLOT]
    assert target2.loc[issue] == target.loc[issue] + 5000
    expected = demand.loc[issue - SLOT] + np.mean([
        demand.loc[issue + steps * SLOT - pd.Timedelta(weeks=w)]
        - demand.loc[issue - SLOT - pd.Timedelta(weeks=w)] for w in range(1, 5)
    ])
    assert x.loc[issue, "baseline_mw"] == pytest.approx(expected)
    assert not fallback.loc[issue]


def test_missing_latest_keeps_historical_baseline():
    index = pd.date_range("2023-01-01", periods=2000, freq="30min", tz="UTC")
    demand = pd.Series(1000., index=index)
    demand.iloc[-2] = np.nan
    x, _, fallback = features(demand, 2)
    assert fallback.iloc[-1]
    assert x.baseline_mw.iloc[-1] == 1000.
    assert np.isnan(x.load_lag_1.iloc[-1])


def test_supplement_rejects_overlap_and_missing_rows_stay_on_grid(tmp_path):
    file = tmp_path / "base.csv"
    pd.DataFrame({"timestamp_utc": ["2024-01-01T00:00Z", "2024-01-01T01:00Z"],
                  "demand_mw": [1000., 1100.]}).to_csv(file, index=False)
    y = load_demand(file, None)
    assert len(y) == 3 and pd.isna(y.iloc[1])
    with pytest.raises(ValueError, match="after"):
        load_demand(file, file)


def test_interval_order_statistic_and_miss_penalty():
    assert calibration_quantile(np.arange(20)) == 18
    y = np.array([1., 7.])
    metrics = interval_metrics(y, np.array([0., 1.]), np.array([2., 4.]))
    assert metrics["coverage"] == 0.5
    assert metrics["interval_score"] == pytest.approx((2 + 3 + 20 * 3) / 2)
