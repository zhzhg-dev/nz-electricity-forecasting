"""Point-only short-gap replay: pairing, label embargo and frozen arithmetic."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, ZONE, boundary
from src.v7 import blend


def _frames(index):
    base = pd.DataFrame(dict(issue_utc=index, target_start_utc=index+12*SLOT,
                             actual_mw=1200., nhits_mw=1000., weather_mw=1200., dry_mw=1100.))
    slow = base[["issue_utc", "target_start_utc", "actual_mw"]].assign(p50=1150.)
    return base, slow


def test_point_archive_matches_frozen_equal_blend():
    f = blend.panel()
    assert f.index.name == "issue_utc" and f.index.is_unique and len(f) == 16008
    assert list(f) == ["actual_mw", "nhits", "weather", "dry_mix", "equal",
                       "slow_mix", "adaptive", "weight"]
    assert f.weight.between(0., 1.).all()
    local = f.index.tz_convert(ZONE)
    assert (f.weight.groupby(local.month).nunique() == 1).all()
    assert (f.weight[local.month == 1] == .5).all()
    np.testing.assert_allclose(f.equal, (f.nhits+f.weather)/2)
    np.testing.assert_allclose(f.adaptive, f.nhits+f.weight*(f.weather-f.nhits))
    for name, expected in [("equal", 35.785895), ("slow_mix", 35.816332),
                           ("dry_mix", 37.735104)]:
        assert (f[name]-f.actual_mw).abs().mean() == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("month", ["2026-04-01", "2026-10-01"])
def test_month_boundary_excludes_midnight_lock_and_future_labels(month):
    first = boundary(month)
    # This label matures exactly at NZ midnight: five minutes too late.
    late = first-pd.Timedelta(days=7)-13*SLOT
    issues = pd.date_range(end=late, periods=blend.PRIOR+1, freq=SLOT)
    # The first archived issue is deliberately not the first local half-hour.
    grid = issues.append(pd.DatetimeIndex([first+SLOT, first+10*SLOT]))
    base, slow = _frames(grid)
    result = blend._combine(base, slow.iloc[::-1])
    assert (result.weight.iloc[:-2] == .5).all()
    # 672 available informative rows, perfect weather, shrink halfway to 50%.
    assert (result.weight.iloc[-2:] == .75).all()
    for frame in (base, slow):
        frame.loc[frame.issue_utc >= late, "actual_mw"] = 300.
    changed = blend._combine(base, slow)
    pd.testing.assert_frame_equal(result[["adaptive", "weight"]], changed[["adaptive", "weight"]])
    # One fewer informative, mature row restores the default.
    base.loc[0, "weather_mw"] = base.loc[0, "nhits_mw"]
    assert (blend._combine(base, slow).weight == .5).all()


def test_spread_weighted_absolute_loss_and_convex_bounds():
    n = blend.PRIOR
    nhits = np.full(n, 1000.)
    thermal = nhits+0.1
    y = nhits.copy()
    # A single large disagreement carries more MAE mass than the near-ties.
    thermal[-1] = 800.
    y[-1] = 950.
    assert blend._weight(nhits, thermal, y) == pytest.approx(.375)
    y[-1] = 500.
    assert blend._weight(nhits, thermal, y) == pytest.approx(.75)
    y[-1] = 2000.
    assert blend._weight(nhits, thermal, y) == pytest.approx(.25)


def test_no_inner_join_or_silent_repair():
    base, slow = _frames(pd.date_range(boundary("2026-01-01"), periods=3, freq=SLOT))
    for bad in (slow.iloc[1:], pd.concat([slow, slow.iloc[-1:]]), slow.assign(actual_mw=5.),
                slow.assign(target_start_utc=slow.target_start_utc+SLOT),
                slow.assign(p50=-1.), slow.assign(p50=np.inf)):
        with pytest.raises(ValueError):
            blend._combine(base, bad)
    with pytest.raises(ValueError):
        blend._combine(base.assign(nhits_mw=np.nan), slow)
