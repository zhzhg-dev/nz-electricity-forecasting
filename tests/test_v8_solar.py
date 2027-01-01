import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, ZONE, boundary
from src.v8 import solar


@pytest.mark.parametrize("day,rise,setting", [
    ("2026-04-05", "06:37", "18:09"),
    ("2026-06-21", "07:33", "17:11"),
    ("2026-09-27", "07:03", "19:21"),
    ("2026-12-21", "05:57", "20:39"),
])
def test_auckland_almanac(day, rise, setting):
    # Local, minute-rounded Auckland almanac, including the two transition days:
    # https://www.timeanddate.com/sun/new-zealand/auckland?month=6&year=2026
    index = pd.DatetimeIndex([day+" 12:00"], tz=ZONE).tz_convert("UTC")
    row = solar.features(index).iloc[0]
    noon = index[0]
    sunrise, sunset = [pd.Timestamp(day+" "+hour, tz=ZONE) for hour in (rise, setting)]
    assert abs(row.since_sunrise_min - (noon-sunrise).total_seconds()/60) < 3
    assert abs(row.until_sunset_min - (sunset-noon).total_seconds()/60) < 3
    assert row.is_daylight == 1


@pytest.mark.parametrize("day,n", [("2026-04-05", 50), ("2026-09-27", 46),
                                   ("2024-02-29", 48)])
def test_daylight_handles_elapsed_time_and_calendar_dates(day, n):
    start = boundary(day)
    idx = pd.date_range(start, periods=n, freq=SLOT, name="target_utc")
    frame = solar.features(idx)
    pd.testing.assert_index_equal(frame.index, idx)
    assert frame.daylight_min.nunique() == 1
    assert frame.is_daylight.iloc[[0, -1]].sum() == 0
    assert frame.is_daylight.diff().abs().sum() == 2
    np.testing.assert_allclose(np.diff(frame.since_sunrise_min), 30.)
    np.testing.assert_allclose(np.diff(frame.until_sunset_min), -30.)
    np.testing.assert_allclose(frame.since_sunrise_min+frame.until_sunset_min, frame.daylight_min)
    pd.testing.assert_frame_equal(frame.iloc[::3], solar.features(idx[::3]))


@pytest.mark.parametrize("idx", [pd.DatetimeIndex(["2026-04-05"]),
                                pd.DatetimeIndex(["2026-04-05 12:01"], tz="UTC"),
                                pd.DatetimeIndex([pd.NaT], tz="UTC")])
def test_invalid_target_time(idx):
    with pytest.raises(ValueError, match="UTC half-hour"):
        solar.features(idx)
