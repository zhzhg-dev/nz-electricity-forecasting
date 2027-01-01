"""Synthetic checks of V8 point baselines, maturity and probability routing."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, boundary
from src.v8 import rpoint as rp


def _inputs(issues):
    panel = pd.DataFrame(dict(target_utc=issues+12*SLOT, route="direct", D10=1700.,
                              weekly=1550., actual_mw=1880.), index=issues)
    wx = pd.DataFrame(dict(auckland_c=14., whangarei_c=17.), index=issues)
    demand = pd.Series(1490., index=issues-25*SLOT)
    ctx = pd.DataFrame(dict(base=panel.D10, holiday=False), index=issues)
    return panel, ctx, wx, demand


def test_monthly_oot_risk_and_fallbacks(monkeypatch):
    first, april = boundary("2024-01-01"), boundary("2024-04-01")
    issues = pd.date_range(first, april+3*SLOT, freq=SLOT, name="issue_utc")
    panel, ctx, wx, demand = _inputs(issues)
    panel.loc[april, "actual_mw"] = np.nan  # predicted even without a target
    wx.loc[april+SLOT, "auckland_c"] = np.nan
    other = april+2*SLOT
    panel.loc[other, ["route", "D10"]] = ["history_gaps", 1550.]
    ctx = ctx.drop(other)
    calls = []

    def points(x, z, y, base, train, test):
        assert not (train & test).any()
        calls.append(issues[test][0])
        # March predictions = 1800; April = 1600. Refitting on March would
        # return 1600, erasing the shift and incorrectly producing high risk.
        level = 1800. if calls[-1] < april else 1600.
        return np.full(test.sum(), level), base[test]

    monkeypatch.setattr(rp, "_points", points)
    result, folds = rp.predict(panel, ctx, wx, demand)
    assert calls == [boundary("2024-03-01"), april]
    pd.testing.assert_index_equal(result.index, issues)
    assert folds.fitted_n.iloc[:2].eq(0).all()
    assert folds.ridge_pool_n.iloc[:3].eq(0).all()
    assert result.at[first, "R0"] == result.at[first, "dry_prob"] == .5
    assert result.at[calls[0], "r0_route"] == "history"
    assert result.at[april, "point_fitted"]
    assert result.at[april, "R0"] == .5/385
    assert result.at[april, "dry_prob"] == 384.5/385
    assert result.loc[april:, "r0_route"].tolist() == ["ridge", "dry", "history", "ridge"]
    assert result.at[april+SLOT, "R0"] == 384.5/385
    assert result.at[other, "R0"] == result.at[other, "dry_prob"] == folds.history_rate.iloc[-1]
    assert result.at[other, "gam_mw"] == result.at[other, "ridge_mw"] == 1550.
    cutoff = april-pd.Timedelta(minutes=5)
    assert folds.cutoff_utc.iloc[-1] == cutoff
    assert folds.last_target_end_utc.iloc[-1] == (cutoff-pd.Timedelta(days=7)).floor(SLOT)
    assert folds.ridge_pool_n.iloc[-1] == (folds.last_target_end_utc.iloc[-1]-calls[0])/SLOT-12

    # Targets ending later than the embargo cannot alter any output.
    panel.loc[panel.target_utc+SLOT > cutoff-pd.Timedelta(days=7), "actual_mw"] = 100.
    pd.testing.assert_frame_equal(result, rp.predict(panel, ctx, wx, demand)[0])


def test_history_window_includes_non_direct_and_excludes_stale_labels():
    now = boundary("2025-05-01")
    issues = pd.DatetimeIndex([now-pd.Timedelta(days=d) for d in (380, 60, 33, 1, 0)])
    panel, ctx, wx, demand = _inputs(issues)
    panel["route"] = "history_gaps"
    panel["actual_mw"] = [100., 1836., np.nan, 100., 100.]
    result, folds = rp.predict(panel, ctx.iloc[:0], wx, demand)
    assert folds.history_n.iloc[-1] == 1
    assert result.at[now, "R0"] == result.at[now, "dry_prob"] == .75


def test_gam_inputs_and_ridge_cap_on_toy_data():
    idx = pd.date_range(boundary("2024-04-07"), periods=120, freq=SLOT)
    panel, ctx, wx, demand = _inputs(idx)
    wx["auckland_c"] = np.arange(len(idx))/10
    direct = np.ones(len(idx), bool)
    x, z = rp._design(panel, ctx, wx, demand, direct, pd.DatetimeIndex(panel.target_utc))
    np.testing.assert_array_equal(z[:, -2], demand.to_numpy())
    np.testing.assert_array_equal(z[:, -1], panel.weekly)
    train = np.arange(len(idx)) < 100
    ridge, gam = rp._points(x, z, np.full(len(idx), 2100.), panel.D10.to_numpy(), train, ~train)
    np.testing.assert_allclose(ridge, 1850.)
    np.testing.assert_allclose(gam, 2100.)
    with pytest.raises(ValueError, match="misaligned"):
        rp.predict(panel, ctx.iloc[::-1], wx, demand)
