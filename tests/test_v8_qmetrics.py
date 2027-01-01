"""Synthetic complete calendars for the Q experiment. No models or weather downloads."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, ZONE, boundary
from src.v8 import qmetrics as qm


def _panels():
    idx = qm._schedule()
    result = {}
    for lag, arms in qm.ARMS.items():
        frame = pd.DataFrame(dict(target_utc=idx+12*SLOT, actual_mw=1000., weekly=1030.,
                                  route="direct", weather_ok=True, fitted=True), index=idx)
        for arm in arms:
            frame["D"+arm[1:3]] = 1020.
            point = 1007. if arm.endswith("1") else 1010.
            frame[arm+"_p05"] = point-9.
            frame[arm+"_p50"] = point
            frame[arm+"_p95"] = point+9.
        result[lag] = frame
    return result


def _fallback(frame, lag, idx):
    frame.loc[idx, "fitted"] = False
    for arm in qm.ARMS[lag]:
        frame.loc[idx, [arm+"_p05", arm+"_p95"]] = np.nan
        base = frame["D"+arm[1:3]].where(frame.route.eq("direct"), frame.weekly)
        frame.loc[idx, arm+"_p50"] = base.loc[idx]


def test_calendar_denominators_and_paired_strategy():
    panels = _panels()
    for lag, frame in panels.items():
        # These are targets in February even though their issues are in January.
        first = boundary("2025-02-01")-12*SLOT
        rows = pd.date_range(first, periods=5, freq=SLOT)
        frame.loc[rows[0], "actual_mw"] = np.nan  # still fitted
        frame.loc[rows[1], "weather_ok"] = False  # demand fallback
        # rows[2] has weather but insufficient training history
        frame.loc[rows[3], "route"] = "history_gaps"  # weekly fallback
        frame.loc[rows[4], "route"] = "no_weekly"
        frame.loc[rows[4], "weekly"] = np.nan
        nz = pd.DatetimeIndex(frame.target_utc).tz_convert(ZONE)
        jan = frame.index[(nz.month == 1) & (nz.year == 2025)]
        frame.loc[jan, "weather_ok"] = False
        _fallback(frame, lag, rows[1:].append(jan))

    result = qm.evaluate(panels)
    coverage = result["coverage"].set_index(["lag_hours", "period"])
    feb = coverage.loc[(8, "2025-02"), :]
    n = 28*48
    assert (feb.scheduled, feb.eligible, feb.ready) == (n, n-3, n-4)
    assert feb.fraction == pytest.approx((n-4)/(n-3))
    assert (feb.fitted, feb.n, feb.served_scored) == (n-4, n-5, n-2)
    assert (feb.missing_weather, feb.cold_start, feb.weekly_fallback, feb.unissued) == (1, 1, 1, 1)
    scores = result["scores"].set_index(["lag_hours", "period", "model"])
    empty = scores.loc[(8, "2025-01", "Q101"), :]
    assert empty.n == 0 and np.isnan(empty.mae_mw) and np.isnan(empty.coverage)
    raw = scores.loc[(8, "2025-02", "Q100"), :]
    assert raw.n == n-5 and raw.mae_mw == raw.rmse_mw == raw.bias_mw == 10.
    assert raw.coverage == 0 and raw.width_mw == 18. and raw.interval_score == 38.
    assert raw.lower_misses == n-5 and raw.upper_misses == 0
    assert [raw.pinball_05, raw.pinball_50, raw.pinball_95] == pytest.approx([.95, 5., .95])
    full = result["strategy"].set_index(["lag_hours", "period", "model"])
    row = full.loc[(8, "2025-02", "Q101"), :]
    assert row.n == n-2 and row.mae_mw == pytest.approx(((n-5)*7 + 2*20 + 30)/(n-2))
    assert full.loc[(8, "2025-01", "Q101"), "mae_mw"] == 20.
    contrasts = result["contrasts"]
    main = contrasts[(contrasts.period == "winter") & (contrasts.contrast == "Q101-Q100")]
    assert len(main) == 2 and (main.n == 2*92*48).all()
    assert (main[["delta_mw", "lo_7d", "hi_7d", "lo_14d", "hi_14d"]] == -3).all().all()
    assert (main.gain_fraction == .30).all()
    assert result["decision"].passed.all()


def test_h2_guardrails_independent_of_pooled_gain(monkeypatch):
    panels = _panels()
    for lag, frame in panels.items():
        nz = pd.DatetimeIndex(frame.target_utc).tz_convert(ZONE)
        winter = nz.month.isin([6, 7, 8])
        if lag == 8:
            # A large gain in 2026 cannot offset a tie in 2025.
            frame.loc[winter & (nz.year == 2025), "Q101_p50"] = 1010.
        else:
            frame.loc[winter, "Q101_p50"] = 1011.
            bad = frame.index[(nz.month == 6) & (nz.year == 2026)]
            frame.loc[bad, "weather_ok"] = False
            _fallback(frame, lag, bad)
    monkeypatch.setattr(qm.paired, "DRAWS", 5)
    result = qm.evaluate(panels)
    rules = result["decision"].set_index("rule").passed
    assert rules["pooled_winter_gain_fraction"] and rules["ready_12h_2026"]
    assert set(rules.index[~rules]) == {
        "gain_2025_winter_mw", "slow_winter_gain_mw", "ready_12h_2026_winter"}
    winter = result["contrasts"].query("period == 'winter' and contrast == 'Q101-Q100'")
    assert winter.n.tolist() == [184*48, (184-30)*48]


def test_no_labels_is_not_evidence():
    panels = _panels()
    for frame in panels.values():
        frame["actual_mw"] = np.nan
    result = qm.evaluate(panels)
    assert not result["decision"].passed.any()
    assert result["coverage"].fraction.isna().all()
    assert result["contrasts"].lo_7d.isna().all()
    assert result["strategy"].mae_mw.isna().all()


def test_reject_incomparable_panels():
    panels = _panels()
    with pytest.raises(ValueError, match="both"):
        qm.evaluate({8: panels[8]})
    frame = panels[8]
    row = frame.index[0]
    frame.loc[row, "actual_mw"] += 1
    with pytest.raises(ValueError, match="mismatched"):
        qm.evaluate(panels)
    frame.loc[row, "actual_mw"] -= 1
    with pytest.raises(ValueError, match="ordered UTC"):
        qm.evaluate({lag: df.iloc[1:] for lag, df in panels.items()})
    frame.loc[row, "Q000_p95"] = 1001.
    with pytest.raises(ValueError, match="quantile triplet"):
        qm.evaluate(panels)
    frame.loc[row, "fitted"] = False
    with pytest.raises(ValueError, match="wrong fallback"):
        qm.evaluate(panels)
    _fallback(frame, 8, frame.index[:1])
    frame.loc[row, "Q000_p50"] += 1
    with pytest.raises(ValueError, match="wrong fallback"):
        qm.evaluate(panels)
