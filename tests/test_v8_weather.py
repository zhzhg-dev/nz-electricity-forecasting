"""Two-site synthetic vintages with overlapping valid hours. No downloads."""
import numpy as np
import pandas as pd
import pytest

from src.config import PATHS
from src.v5 import weather as v5
from src.v8.weather import coverage, match

DAY = pd.Timestamp("2026-07-01", tz="UTC")
HOUR = pd.Timedelta(hours=1)
ISSUES = pd.DatetimeIndex([DAY+8.5*HOUR, DAY+14.5*HOUR])


@pytest.fixture
def archive():
    # Each forecast is identifiable by run, lead and site, even for one valid hour.
    rows = [(run, run+h*HOUR, site, 8.0+day+0.25*h-3*idx)
            for day, run in enumerate(pd.date_range(end=DAY, periods=10, freq="D"))
            for h in range(48)
            for idx, site in enumerate(("Auckland", "Whangarei"))]
    return pd.DataFrame(rows, columns=["init_utc", "valid_utc", "site", "temperature_c"])


@pytest.mark.parametrize("lag", [8, 12])
def test_arrival_boundary_and_complete_v5_feature_parity(archive, lag):
    issues = pd.date_range(DAY+lag*HOUR, periods=4, freq="30min")
    init, x = match(archive, issues, lag)
    assert isinstance(init, pd.DatetimeIndex)
    assert init.tolist() == [DAY-24*HOUR, DAY, DAY, DAY]
    _, original = v5.weather_inputs(archive, issues, lag)
    original.index = issues
    expected = original.drop(columns=["heating_change", "ramp_diff_1d", "ramp_diff_7d"])
    pd.testing.assert_frame_equal(x, expected, check_dtype=False, check_freq=False)

    # At exactly 08:00/12:00 the new run has not cleared the five-minute cutoff.
    archive.loc[archive.init_utc >= DAY, "temperature_c"] += 1000
    _, changed = match(archive, issues, lag)
    pd.testing.assert_series_equal(changed.iloc[0], x.iloc[0])
    assert changed.auckland_c.iloc[1] - x.auckland_c.iloc[1] == pytest.approx(1000)


@pytest.mark.parametrize("days,hours", [(0, 0), (0, 5), (1, 0), (7, 0)])
@pytest.mark.parametrize("drop_key", [True, False])
def test_incomplete_pair_invalidates_only_affected_issue(archive, days, hours, drop_key):
    init, complete = match(archive, ISSUES, 8)
    run = DAY-days*24*HOUR
    key = ((archive.init_utc == run) & (archive.valid_utc == run+(14-hours)*HOUR)
           & (archive.site == "Whangarei"))
    assert key.sum() == 1
    if drop_key:
        archive = archive.loc[~key]
    else:
        archive.loc[key, "temperature_c"] = np.nan
    vintage, damaged = match(archive, ISSUES, 8)
    pd.testing.assert_index_equal(vintage, init)
    pd.testing.assert_index_equal(damaged.index, ISSUES)
    assert damaged.iloc[0].isna().all()
    assert damaged.iloc[1].notna().all()
    pd.testing.assert_series_equal(damaged.iloc[1], complete.iloc[1])


def test_unused_nine_hour_temperatures_not_required(archive):
    issues = ISSUES[:1]
    _, complete = match(archive, issues, 8)
    # Target at 14 UTC: 05 UTC was only needed for V5's removed ramp terms.
    trimmed = archive.loc[archive.valid_utc != archive.init_utc+5*HOUR]
    _, after = match(trimmed, issues, 8)
    assert after.notna().all().all()
    pd.testing.assert_frame_equal(after, complete)


@pytest.mark.parametrize("issues,lag", [
    (ISSUES, 9), (ISSUES.tz_localize(None), 8), (ISSUES.tz_convert("Pacific/Auckland"), 8),
    (ISSUES[::-1], 8), (ISSUES.repeat(2), 8), (ISSUES+pd.Timedelta(minutes=1), 8),
])
def test_reject_invalid_clock_or_lag(archive, issues, lag):
    with pytest.raises(ValueError):
        match(archive, issues, lag)


def test_reject_duplicate_temperature_key(archive):
    duplicate = archive.loc[archive.init_utc == DAY].iloc[[28]]
    with pytest.raises(ValueError):
        match(pd.concat([archive, duplicate], ignore_index=True), ISSUES, 8)


def test_bundled_archive_reproduces_availability_only():
    observed = coverage()
    public = pd.read_csv(PATHS.reports/"v8/weather_coverage.csv")
    pd.testing.assert_frame_equal(observed, public, rtol=0, atol=1e-8)
    winter = observed[observed.period == "winter"]
    assert winter.loc[winter.year == 2025, "ready"].eq(0).all()
    assert winter.loc[winter.year == 2026, "ready"].eq(4416).all()
