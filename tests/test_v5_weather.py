"""Boundary, calibration and saved-case checks. No downloads or CatBoost refit."""
import json

import numpy as np
import pandas as pd
import pytest

from src.v5 import weather as w


@pytest.fixture(scope="module")
def archive():
    return w.load_archive()


@pytest.fixture(scope="module")
def cases():
    dates = ["issue_utc", "target_start_utc", "cutoff_utc", "fit_utc", "init_utc"]
    return pd.read_csv(w.CASES, parse_dates=dates)


@pytest.mark.parametrize("lag", [8, 12])
def test_forecasts_must_arrive_before_five_minute_cutoff(archive, lag):
    init = pd.Timestamp("2026-07-01", tz="UTC")
    first = init + pd.Timedelta(hours=lag)
    grid = pd.DatetimeIndex([first, first + w.SLOT])
    vintage, inputs = w.weather_inputs(archive, grid, lag)
    assert vintage.tolist() == [init - pd.Timedelta(days=1), init]
    poisoned = archive.copy()
    poisoned.loc[poisoned.init_utc >= init, "temperature_c"] += 2000
    _, after = w.weather_inputs(poisoned, grid, lag)
    pd.testing.assert_series_equal(inputs.iloc[0], after.iloc[0])
    assert after.auckland_c.iloc[1] - inputs.auckland_c.iloc[1] == pytest.approx(2000)


def test_same_run_analogues_and_incomplete_forecasts(archive):
    issues = pd.DatetimeIndex([pd.Timestamp("2026-09-26 14:30:00", tz="UTC")])
    init, x = w.weather_inputs(archive, issues, 8)
    valid = (issues[0]+w.LEAD*w.SLOT).floor("h")
    keys = (archive.init_utc == init[0]) & (archive.valid_utc == valid)
    auckland = archive.loc[keys & (archive.site == "Auckland"), "temperature_c"].item()
    assert x.auckland_c.item() == auckland
    prev = ((archive.init_utc == init[0]-pd.Timedelta(days=7))
            & (archive.valid_utc == valid-pd.Timedelta(days=7)))
    heating = (18.-archive.temperature_c).clip(lower=0.)
    expected = heating[keys].mean()-heating[prev].mean()
    assert x.heat_diff_7d.item() == pytest.approx(expected)
    with pytest.raises(ValueError, match="Missing weather"):
        w.weather_inputs(archive[~prev], issues, 8)


def test_calibration_uses_neighboring_predictions_not_observed_class():
    past = np.array([1780., 1840., 1860., 980., 2120., 1500.])
    actual = np.array([1810., 1830., 1900., 1510., 2200., 1810.])
    query = np.array([960., 1236., 1775., 1852., 2200.])
    q, risk = w.conditional(past, actual, query, n=3)
    for k, pred in enumerate(query):
        idx = np.argsort(np.abs(past-pred))[:3]
        draws = pred + (actual-past)[idx]
        np.testing.assert_allclose(q[k], np.quantile(draws, w.ALPHAS))
        assert risk[k] == pytest.approx(((draws >= w.THRESHOLD).sum()+.5)/4)
    with pytest.raises(ValueError, match="Invalid calibration"):
        w.conditional(past, actual, query, n=7)


def test_immature_labels_cannot_change_monthly_predictions(archive):
    issues = pd.date_range(w.START, w.FIRST_FIT + 4*w.SLOT, freq=w.SLOT)
    x = pd.DataFrame({"pred_mw": 1500 + 300*np.sin(np.arange(len(issues))*.12)})
    y = x.pred_mw.to_numpy() + np.cos(np.arange(len(issues))*.2)
    original, _ = w.walk_forward(issues, x, y, archive, "weather")
    immature = issues + (w.LEAD+1)*w.SLOT + w.BUFFER > w.FIRST_FIT - w.MARGIN
    y[immature] += 5000
    changed, _ = w.walk_forward(issues, x, y, archive, "weather")
    pd.testing.assert_frame_equal(changed.drop(columns="actual_mw"), original.drop(columns="actual_mw"))


def test_export_provenance_and_alignment(cases, archive):
    manifest = json.loads(w.RECORD.read_text())
    for file in [w.ARCHIVE, w.CASES, w.V4, *[w.SNAPSHOTS/f"{n}.csv.gz" for n in w.SOURCES]]:
        assert manifest["sha256"][file.name] == w.digest(file.read_bytes())
    assert pd.Timestamp(manifest["base_last_target_end"]) + w.BUFFER <= w.START - w.MARGIN
    w.validate(cases)
    v4 = w.reference(w.history(w.SNAPSHOTS))
    keys = ["target_start_utc", "actual_mw", *w.FIELDS, "risk"]
    actual = cases[cases.model == "v4"].set_index("issue_utc")
    pd.testing.assert_frame_equal(actual[keys], v4[keys])
    for name in ("weather", "weather_slow"):
        arm = cases[cases.model == name]
        init, x = w.weather_inputs(archive, pd.DatetimeIndex(arm.issue_utc), w.LAGS[name])
        np.testing.assert_array_equal(init, arm.init_utc)
        for site in ("auckland_c", "whangarei_c"):
            np.testing.assert_allclose(arm[site], x[site])


def test_saved_scores_and_every_fold(cases):
    expected = pd.read_csv(w.SCORES)
    pd.testing.assert_frame_equal(w.score(cases), expected, atol=1e-7, rtol=0.)
    assert sorted(expected.n.unique()) == [4416, 16008]
    assert sorted(expected.high_n.unique()) == [799, 838]
    dates = ["fit_utc", "first_issue_utc", "last_label_end_utc"]
    folds = pd.read_csv(w.FOLDS, parse_dates=dates)
    assert folds.groupby("model").size().to_dict() == dict.fromkeys(w.LAGS, 13)
    assert (folds.fit_utc == folds.first_issue_utc-w.MARGIN).all()
    assert (folds.last_label_end_utc+w.BUFFER <= folds.fit_utc).all()
    assert (folds.calibration_n >= w.NEIGHBORS).all()
    assert (folds.groupby("fit_utc").train_n.nunique() == 1).all()
    assert (folds.groupby("fit_utc").calibration_n.nunique() == 1).all()
