"""Small synthetic onset panels; no CatBoost or live-data fit."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, boundary
from src.v9 import model


@pytest.fixture
def data():
    first = boundary("2025-01-01")
    # Last mature target ends 23:30 NZ, followed by a still-embargoed 00:00 end.
    latest = first-pd.Timedelta(days=7)-14*SLOT
    days = [boundary("2024-11-01")+d*48*SLOT+i*SLOT for d in range(15) for i in range(10)]
    keys = pd.DatetimeIndex(days, name="issue_utc").append([
        pd.date_range(latest-SLOT, periods=3, freq=SLOT, name="issue_utc"),
        pd.date_range(first-SLOT, periods=7, freq=SLOT, name="issue_utc"),
    ])
    panel = pd.DataFrame(dict(
        target_utc=keys+12*SLOT, target_end_utc=keys+13*SLOT, scored=keys >= first,
        route="direct", D10=1520., actual_mw=1600., previous_mw=1500.,
    ), index=keys)
    context = pd.DataFrame(dict(base=panel.D10, weekend=False), index=keys)
    wx = pd.DataFrame(dict(auckland_c=14.), index=keys)
    points = pd.DataFrame(dict(R0=.25, ridge_mw=1500., point_fitted=True, r0_route="ridge"),
                          index=keys)
    points.loc[first, ["R0", "ridge_mw"]] = [.6, 1650.]
    points.loc[first+2*SLOT, "r0_route"] = "history"
    wx.loc[first+SLOT, "auckland_c"] = np.nan
    label = pd.Series(0., index=keys)
    for i in (1, 3):
        label.iloc[i:150:10] = 1.
    label.loc[first] = np.nan
    return panel, context, wx, points, label


def test_cutoff_adjacency_and_hidden_truth(data, monkeypatch):
    panel, ctx, wx, points, label = data
    runs = []

    def stub(x, y, test):
        runs.append((x.copy(), y.copy(), test.copy()))
        return np.full(len(test), .1), np.full(len(test), .15)

    monkeypatch.setattr(model, "_predict", stub)
    scores, audit = model.fit(*data)
    fold = audit.iloc[0]
    first = boundary("2025-01-01")
    assert fold.cutoff_utc == first-pd.Timedelta(minutes=5)
    assert fold.last_target_end_utc == first-pd.Timedelta(days=7)-SLOT
    assert (fold.train_n, fold.positive_n, fold.negative_n, fold.positive_days) == (136, 30, 106, 15)
    assert (fold.scheduled, fold.fitted_n, fold.fallback_n, fold.history_n) == (6, 3, 3, 152)
    assert scores.index.equals(panel.index[panel.scored])
    # The first January forecast uses the unscored Dec 31 prediction despite a missing label.
    assert scores.fitted.tolist() == [True, False, False, False, True, True]
    np.testing.assert_allclose(scores.loc[first, ["edge", "linear", "tree"]].to_numpy(float),
                               [.6*.75, .1, .15])
    np.testing.assert_allclose(scores.loc[~scores.fitted, ["edge", "linear", "tree"]], 30.5/153)
    x, y, test = runs[0]
    assert x.shape == (136, 12) and test.shape == (3, 12) and y.sum() == 30
    np.testing.assert_allclose(test[0, :3], [.6, .25, .35])
    np.testing.assert_allclose(test[0, 6:9], [1650., 1500., 150.])

    # Mutate hidden observations, prior true targets and every not-yet-mature label.
    panel["actual_mw"] += 1000.
    panel["previous_mw"] = np.nan
    label.loc[panel.target_end_utc > fold.last_target_end_utc] = 1.
    again, repeated = model.fit(*data)
    pd.testing.assert_frame_equal(again, scores)
    pd.testing.assert_frame_equal(repeated, audit)
    for a, b in zip(runs[0], runs[1], strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("short", ["events", "days", "negative"])
def test_cold_route_never_fits(data, monkeypatch, short):
    label = data[-1]
    if short == "events":
        label.iloc[1] = 0.
    elif short == "days":
        label.iloc[[1, 3, 15, 17]] = [0., 0., 1., 1.]
    else:
        label.iloc[21:31] = np.nan
        label.iloc[[21, 23]] = 1.
    monkeypatch.setattr(model, "_predict", lambda *a: pytest.fail("cold fit"))
    scores, folds = model.fit(*data)
    assert folds.cold_start.all() and not scores.fitted.any()
    np.testing.assert_allclose(scores[["edge", "linear", "tree"]], folds.history_rate.iloc[0])


def test_true_gap_and_blocked_input_columns(data, monkeypatch):
    monkeypatch.setattr(model, "_predict",
                        lambda x, y, test: (np.zeros(len(test)), np.ones(len(test))))
    first = boundary("2025-01-01")
    scores, _ = model.fit(*(v.drop(first-SLOT) for v in data))
    assert not scores.at[first, "fitted"]
    panel, ctx, wx, points, label = data
    with pytest.raises(ValueError, match="unexpected"):
        model.fit(panel, ctx.assign(previous_mw=panel.previous_mw), wx, points, label)
    for i in range(1, 5):
        invalid = list(data)
        invalid[i] = invalid[i].iloc[::-1]
        with pytest.raises(ValueError, match="misaligned"):
            model.fit(*invalid)
