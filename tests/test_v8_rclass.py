"""Synthetic H4 checks; the monthly CatBoost fit is replaced with a spy."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, boundary
from src.v8 import rclass


def _days(first):
    return pd.DatetimeIndex([boundary(first) + day*48*SLOT + i*SLOT
                             for day in range(20) for i in range(10)])


@pytest.fixture
def schedule(monkeypatch):
    past = _days("2023-11-01").append(
        pd.date_range(boundary("2023-12-24") + 34*SLOT, periods=2, freq=SLOT))
    history = np.r_[np.tile([1836., 1835.], 100), 1400., 1400.]
    jan = _days("2024-01-01").append(
        pd.date_range(boundary("2024-01-24") + 34*SLOT, periods=2, freq=SLOT))
    feb = pd.date_range(boundary("2024-02-01"), periods=4, freq=SLOT)
    issues = jan.append(feb).append(pd.DatetimeIndex([boundary("2024-03-01")]))
    panel = pd.DataFrame(dict(target_utc=issues+12*SLOT, route="direct",
                              actual_mw=np.r_[history, 2000., 1700., 2100., np.nan, np.nan]),
                         index=issues)
    panel.loc[feb[2], "route"] = "missing_last"
    wx = pd.DataFrame({"temp": np.arange(len(issues), dtype=float)}, index=issues)
    wx.loc[feb[1], "temp"] = np.nan
    wx.loc[feb[0], "temp"] = 10000.  # Must not affect February scaling.
    fallback = pd.Series(.07, index=issues)

    def design(demand, frame, direct):
        keys = past.append(frame.index[direct])
        return keys, np.zeros((len(keys), 57)), np.r_[history, frame.actual_mw[direct]]

    monkeypatch.setattr(rclass, "_design", design)
    return None, panel, wx, fallback


def test_forward_calibration_and_matched_weather(schedule, monkeypatch):
    classifier, calls = [], []

    def classify(train, y, test):
        assert train.shape == (len(y), 57)
        classifier.append(len(train))
        return np.full(len(test), .2)

    def logistic(train, y, test, *, platt=False):
        calls.append((train, y, test, platt))
        return np.full(len(test), .3 if platt else (.4 if train.shape[1] == 1 else .5))

    monkeypatch.setattr(rclass, "_classify", classify)
    monkeypatch.setattr(rclass, "_logistic", logistic)
    result, folds = rclass.predict(*schedule)
    assert classifier == [201, 403, 406]
    assert folds.cal_n.tolist() == [0, 201, 204]
    assert folds.weather_n.tolist() == [0, 201, 203]
    assert folds.train_positive_days.iloc[0] == 20
    assert folds.train_last_target_end_utc.iloc[0] == pd.Timestamp("2023-12-24 10:30Z")
    assert folds.cal_last_target_end_utc.iloc[1] == pd.Timestamp("2024-01-24 10:30Z")
    assert result.r1_route.iloc[:202].eq("raw").all()
    assert result.r2_route.iloc[:202].eq("r1_cold").all()
    assert result.r1_route.iloc[-5:].tolist() == ["platt", "platt", "empirical", "platt", "platt"]
    assert result.r2_route.iloc[-5:].tolist() == [
        "logistic", "r1_no_weather", "r1_no_classifier", "logistic", "logistic"]
    assert np.isnan(result.R1_raw.iloc[-3])
    assert result.R2dry.iloc[-5:].tolist() == [.4, .3, .07, .4, .4]
    assert result.R2.iloc[-5:].tolist() == [.5, .3, .07, .5, .5]
    for platt, dry, wet in (calls[:3], calls[3:]):
        assert platt[3] and not dry[3] and not wet[3]
        np.testing.assert_allclose(platt[0], np.log(.2/.8))
        np.testing.assert_array_equal(dry[1], wet[1])
        np.testing.assert_array_equal(dry[0], wet[0][:, :1])
        np.testing.assert_allclose(dry[2], np.log(.3/.7))
        np.testing.assert_allclose(wet[0][:, 1].mean(), 0., atol=1e-12)
        np.testing.assert_allclose(wet[0][:, 1].std(), 1.)
    # March sees January raw and February calibrated R1 as actually issued.
    np.testing.assert_allclose(calls[-1][0][:202, 0], np.log(.2/.8))
    assert calls[-1][0][-1, 0] == pytest.approx(np.log(.3/.7))


def test_no_classifier_means_no_calibration_history(schedule, monkeypatch):
    original = rclass._design

    def cold(*args):
        keys, x, y = original(*args)
        y[:] = 1200.
        return keys, x, y

    monkeypatch.setattr(rclass, "_design", cold)
    monkeypatch.setattr(rclass, "_classify", lambda *args: pytest.fail("cold fit"))
    result, folds = rclass.predict(*schedule)
    assert result.R1_raw.isna().all()
    assert result[["R1", "R2dry", "R2"]].eq(.07).all().all()
    assert folds[["raw_n", "cal_n", "weather_n"]].eq(0).all().all()


def test_pool_thresholds_and_logit_clip():
    keys = _days("2024-01-01")
    event = np.tile([True, False], 100)
    mask = np.ones(200, dtype=bool)
    assert rclass._pool({}, "test", keys, event, mask)
    for omitted in [0, 1]:
        assert not rclass._pool({}, "test", keys, event, np.arange(200) != omitted)
    concentrated = pd.date_range(keys[0], periods=200, freq=SLOT)
    assert not rclass._pool({}, "test", concentrated, event, mask)
    np.testing.assert_allclose(rclass._logit(np.array([0., 1.])).ravel(),
                               np.log([1/9999., 9999.]))


def test_d10_features_hide_recent_load_and_keep_december_seam():
    first = boundary("2024-01-01")
    grid = pd.date_range(boundary("2023-11-01"), boundary("2024-01-02"), freq=SLOT)
    demand = pd.Series(np.arange(len(grid), dtype=float) + 1000., index=grid)
    issues = pd.DatetimeIndex([first])
    panel = pd.DataFrame({"actual_mw": [np.nan]}, index=issues)
    direct = np.array([True])
    keys, x, y = rclass._design(demand, panel, direct)
    assert keys[-2:].equals(pd.DatetimeIndex([first-SLOT, first]))
    assert x.shape == (len(keys), 57)
    assert np.isnan(y[-1])
    demand.loc[first-24*SLOT:] += 200.
    _, changed, _ = rclass._design(demand, panel, direct)
    np.testing.assert_array_equal(changed[-1], x[-1])
