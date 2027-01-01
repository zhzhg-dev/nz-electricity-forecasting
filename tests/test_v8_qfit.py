"""No network or CatBoost: exercise time boundaries, shared masks and fallbacks."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, boundary
from src.v8 import qfit


@pytest.fixture
def sample(monkeypatch):
    first = boundary("2025-01-01")
    # NZDT: 17:00 on Dec 24 clears the 23:55 cutoff; 17:30 fails it by 5 min.
    last = boundary("2024-12-24") + pd.Timedelta(hours=17)
    history = pd.date_range(end=last + SLOT, periods=1347, freq=SLOT)
    issues = history.append(pd.date_range(first, periods=3, freq=SLOT))
    panel = pd.DataFrame(dict(target_utc=issues + 12*SLOT, actual_mw=600.,
                              route="direct", weekly=400., scored=issues >= first), index=issues)
    panel.loc[issues[[0, -3]], "actual_mw"] = np.nan
    panel.loc[issues[-1], "route"] = "weekly"
    features = {}
    for i, key in enumerate(("D00", "D01", "D10", "D11")):
        panel[key] = np.where(panel.route == "direct", 500. + i, panel.weekly)
        features[key] = pd.DataFrame(dict(base=panel[key].iloc[:-1],
                                           row=np.arange(len(issues)-1)))
    wx = pd.DataFrame({"temperature": 10.}, index=issues)
    wx.loc[issues[[1, -2]], "temperature"] = np.nan

    def match(archive, index, lag):
        assert index.equals(issues)
        return None, archive + lag

    monkeypatch.setattr(qfit.weather, "match", match)
    return panel, features, wx


@pytest.mark.parametrize("lag,arms", [
    (8, ("Q001", "Q100", "Q101", "Q010", "Q011", "Q000", "Q111", "Q110")),
    (12, ("Q100", "Q101")),
])
def test_monthly_support_and_rearrangement(sample, monkeypatch, lag, arms):
    panel, features, wx = sample
    calls = []

    def predict(x, residual, test):
        calls.append((x, residual, test))
        return np.array([[7., -2000., 1.]])

    monkeypatch.setattr(qfit.quantiles, "_fit_predict", predict)
    frame, folds = qfit.fit(panel, features, wx, lag)
    pd.testing.assert_frame_equal(frame[panel.columns], panel.loc[panel.scored])
    assert frame.weather_ok.tolist() == frame.fitted.tolist() == [True, False, False]
    assert folds.arm.tolist() == list(arms)
    assert folds.train_n.eq(1344).all() and folds.train_days.ge(28).all()
    assert folds.cutoff_utc.eq(pd.Timestamp("2024-12-31 10:55Z")).all()
    assert folds.last_target_end_utc.eq(pd.Timestamp("2024-12-24 10:30Z")).all()
    assert folds.crossings.eq(1).all() and folds.fitted_n.eq(1).all()
    for arm, (x, residual, test) in zip(arms, calls, strict=True):
        base = frame["D" + arm[1:3]].iloc[0]
        np.testing.assert_array_equal(x[:, 1], np.arange(2, 1346))
        np.testing.assert_array_equal(residual, 600. - base)
        assert test[0, 0] == base
        assert x.shape[1] == test.shape[1] == 2 + int(arm[-1])
        if arm.endswith("1"):
            assert (x[:, -1] == 10 + lag).all() and test[0, -1] == 10 + lag
        assert frame[arm + "_p50"].tolist() == [base + 1, base, 400.]
        assert frame[arm + "_p05"].iloc[0] == 0.
        assert frame[arm + "_p95"].iloc[0] == base + 7
        assert frame[[arm + "_p05", arm + "_p95"]].iloc[1:].isna().all().all()


def test_cold_start_never_fits_or_fabricates_intervals(sample, monkeypatch):
    panel, features, wx = sample
    wx.iloc[2, 0] = np.nan
    monkeypatch.setattr(qfit.quantiles, "_fit_predict", lambda *args: pytest.fail("cold fit"))
    frame, folds = qfit.fit(panel, features, wx, 8)
    assert folds.train_n.eq(1343).all() and folds.cold_start.all()
    assert frame.weather_ok.any() and not frame.fitted.any()
    for arm in qfit.ARMS:
        assert frame[arm + "_p50"].equals(frame["D" + arm[1:3]])
        assert frame[[arm + "_p05", arm + "_p95"]].isna().all().all()


def test_reject_misaligned_feature_rows(sample):
    panel, features, wx = sample
    features["D10"] = features["D10"].iloc[::-1]
    with pytest.raises(ValueError, match="misaligned D10"):
        qfit.fit(panel, features, wx, 8)


def test_next_month_adds_matured_labels_only(sample, monkeypatch):
    panel, features, wx = sample
    # Move the middle scheduled row into February; January's unlabeled
    # prediction remains unavailable even though its time embargo has ended.
    new_issues = panel.index[:-2].append(pd.date_range(boundary("2025-02-01"),
                                                        periods=2, freq=SLOT))
    panel.index = wx.index = new_issues
    panel["target_utc"] = new_issues + 12*SLOT
    for x in features.values():
        x.index = new_issues[:-1]
    wx.iloc[-2, 0] = 9.
    monkeypatch.setattr(qfit.weather, "match", lambda archive, issues, lag: (None, archive))
    monkeypatch.setattr(qfit.quantiles, "_fit_predict",
                        lambda x, residual, test: np.zeros((len(test), 3)))
    frame, folds = qfit.fit(panel, features, wx, 12)
    assert frame.fitted.tolist() == [True, True, False]
    assert folds.month.tolist() == [1, 1, 2, 2]
    assert folds.train_n.tolist() == [1344, 1344, 1345, 1345]
    assert folds.last_target_end_utc.iloc[-1] == pd.Timestamp("2024-12-24 11:00Z")
