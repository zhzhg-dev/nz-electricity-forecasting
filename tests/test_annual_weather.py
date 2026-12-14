"""Check as-of selection, monthly folds, and the complete archived weather results offline."""

import numpy as np
import pandas as pd
import pytest

from src.config import PATHS
from src.models.annual_weather import (
    FIRST, LAGS, RUNS, SITES, SLOT, SNAPSHOTS, STOP, VARIANTS, folds, history,
    load_archive, paired_weather, score,
)


def test_older_complete_run_used_until_arrival_and_scenarios_share_the_missing_mask():
    init = RUNS[1]
    issues = pd.DatetimeIndex([init + pd.Timedelta(hours=h) for h in (8.5, 9, 12)])
    rows = []
    for run in RUNS[:2]:
        for site in SITES:
            for issue in issues:
                if run == RUNS[0] and issue == issues[1] and site == "Whangarei":
                    continue
                rows.append({"init_utc": run, "valid_utc": (issue + 12 * SLOT).floor("h"),
                             "site": site, "temperature_c": 18.5})
    matches, paired = paired_weather(pd.DataFrame(rows), issues, 12)
    assert matches[8].init_utc.tolist() == [init] * 3
    assert matches[12].init_utc.tolist() == [RUNS[0], pd.NaT, init]
    assert paired.tolist() == [True, False, True]


@pytest.mark.parametrize("steps", [12, 48])
def test_monthly_fits_purge_unobserved_labels_and_preserve_dst(steps):
    issues = pd.date_range(RUNS[0], STOP, freq=SLOT, inclusive="left")
    spans = list(folds(issues, steps, pd.Series(True, index=issues)))
    assert len(spans) == 12
    assert sum(test.sum() for _, _, test in spans) == 365 * 48
    assert spans[4][2].sum() == 30 * 48 + 2  # April: local hour repeats.
    assert spans[9][2].sum() == 30 * 48 - 2  # September: local hour skipped.
    for fit_at, train, test in spans:
        assert issues[train][-1] + (steps + 1) * SLOT == fit_at == issues[test][0]


def test_archive_predictions_and_metrics_reconcile():
    archive = load_archive()
    demand = history(SNAPSHOTS)
    frame = pd.read_csv(PATHS.reports / "annual_weather_predictions.csv.gz",
                        parse_dates=["fit_utc", "issue_utc", "target_utc", "init_utc"])
    expected = demand.loc[(demand.index >= FIRST) & (demand.index < STOP)]
    assert len(frame) == len(expected) * len(LAGS) * 2
    for horizon in (6, 24):
        issues = expected.index - pd.Timedelta(hours=horizon)
        matches, paired = paired_weather(archive, issues, 2 * horizon)
        for lag in LAGS:
            rows = frame[(frame.lag_hours == lag) & (frame.horizon_hours == horizon)]
            assert pd.DatetimeIndex(rows.target_utc).equals(expected.index)
            assert pd.DatetimeIndex(rows.issue_utc).equals(issues)
            assert pd.DatetimeIndex(rows.init_utc).equals(pd.DatetimeIndex(matches[lag].init_utc))
            np.testing.assert_array_equal(rows.paired_weather, paired)
            np.testing.assert_allclose(rows.actual_mw, expected, equal_nan=True)
            assert (rows.fit_utc <= rows.issue_utc).all()
            for name in VARIANTS:
                np.testing.assert_array_equal(rows[name + "_mw"].notna(), paired)
    metrics = pd.read_csv(PATHS.reports / "annual_weather.csv")
    pd.testing.assert_frame_equal(metrics, score(frame), atol=1.e-8, rtol=0)
