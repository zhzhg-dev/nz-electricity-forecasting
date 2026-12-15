import json

import numpy as np
import pandas as pd
import pytest

from src.config import PATHS
from src.models import registry
from src.models.demand_v2 import HORIZON_STEPS, SLOT
from src.v4 import release
from src.v4.features import design
from src.v4.model import FIELDS, predict_candidate
from src.v4.stack import fit_gate

N = registry.HISTORY


def series():
    index = pd.date_range("2026-03-10", periods=N+100, freq=SLOT, tz="UTC")
    return pd.Series(np.arange(len(index), dtype=float)+800, index=index)


@pytest.mark.parametrize("delay", range(8))
def test_grid_matches_request_even_across_dst_and_holes(delay):
    s = series()
    i = N+12
    s.iloc[i-48] = np.nan
    ref = design(s, i, HORIZON_STEPS, delay)
    s.iloc[i-delay:] = 9000
    pd.testing.assert_frame_equal(ref, design(s, i, HORIZON_STEPS, delay))
    s.iloc[i-delay:] = np.nan
    request = s.iloc[i-N:i]
    actual = design(request, N, HORIZON_STEPS, 0)
    pd.testing.assert_frame_equal(ref, actual)
    assert (actual.delay == delay).all()
    assert (actual.effective == actual.lead + delay + 1).all()
    assert (actual["last"] == s.iloc[i-delay-1]).all()


def test_rejects_incomplete_history():
    s = series().iloc[:N].copy()
    for bad in [s.iloc[1:], s.iloc[::-1], s.tz_localize(None), s.shift(13), s.shift(-8)]:
        with pytest.raises(ValueError):
            predict_candidate({}, bad)
    s.iloc[N + 1 - np.arange(1, 5)*336] = np.nan
    with pytest.raises(ValueError, match="seasonal"):
        design(s, N, 1, 0)


def test_immutable_rollbacks_and_scope(tmp_path_factory):
    pytest.importorskip("catboost")
    root = tmp_path_factory.mktemp("trusted")
    champion = registry.publish({"weights": {1:.1}}, root)
    staged = registry.publish({"weights": {1:.3}}, root, activate_now=False)
    assert registry.current(root)[0] == champion
    registry.activate(staged, root)
    assert registry.current(root)[0] == staged
    directory = root/"v4"
    a = release.stage({"index": 1}, {}, directory)
    b = release.stage({"index": 2}, {}, directory)
    assert not (directory/"active").exists()
    for key in (a, b, a):
        release.activate(key, directory)
        assert release.load_candidate(directory)[0] == key
    assert registry.current(root)[0] == staged
    with pytest.raises(ValueError):
        release.verify("../x", directory)
    (directory/b/"model.joblib").write_bytes(b"not a model")
    with pytest.raises(ValueError):
        release.activate(b, directory)
    assert release.load_candidate(directory)[0] == a


def test_gate_has_the_correct_direction():
    x = np.ones((10, 1))
    experts = np.tile([5., 100.], (10, 1))
    beta = fit_gate(x, experts, np.full(10, 6.))
    assert beta[0, 0] > beta[0, 1]


def test_adaptive_feedback_waits_for_end_plus_lag():
    pytest.importorskip("catboost")
    from src.v4.study import adaptive, holm, wis
    issues = series().index[:80]
    truth = np.full(80, 100.)
    raw = np.tile([80, 85, 90, 100, 110, 115, 120], (80, 1))
    lo = adaptive(issues, issues+13*SLOT, truth, raw, 5, 4)[0]
    truth[0] = 999
    changed = adaptive(issues, issues+13*SLOT, truth, raw, 5, 4)[0]
    np.testing.assert_array_equal(lo[:18], changed[:18])
    assert changed[18] < lo[18]
    np.testing.assert_allclose(holm([.025, .01, .2]), [.05, .03, .2])
    assert wis([100], raw[:1])[0] == pytest.approx(10 / 3.5)


def test_metrics_reconcile_export():
    path = PATHS.reports
    meta = json.loads((path/"v4_study.json").read_text())
    rows = path/"v4_predictions.csv.gz"
    assert registry.digest(rows.read_bytes()) == meta["cases_sha256"]
    cols = ["issue_utc", "horizon_hours", "delay_slots", "policy_mw", "actual_mw", "risk", *FIELDS]
    x = pd.read_csv(rows, usecols=cols)
    assert not x.duplicated(cols[:3]).any()
    assert len(x) == meta["rows"] == 512016
    assert x.risk.between(0, 1).all()
    assert (np.diff(x[list(FIELDS)], axis=1) >= 0).all()
    scores = pd.read_csv(path/"v4_metrics.csv")
    index = ["horizon_hours", "delay_slots"]
    full = scores[scores.period == "Jan–Nov 2026"].set_index(index).sort_index()
    assert len(full) == 32 and (full.holm_p >= full.dm_p).all()
    err = x[["policy_mw","p50"]].sub(x.actual_mw, axis=0).abs()
    paired = (err.p50-err.policy_mw).groupby([x[c] for c in index]).mean()
    np.testing.assert_allclose(paired, full.delta, atol=2e-6)
    assert scores.loc[scores.high_n == 0, "ap"].isna().all()


def test_real_catboost_roundtrip_and_http(tmp_path_factory, monkeypatch):
    pytest.importorskip("catboost")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from src import api
    from src.smoke import sample
    from src.v4.train import CatBoostRegressor, CatBoostClassifier, LEVELS, COMMON, calibrate

    s = series()
    x = design(s, np.arange(N, N+80), np.tile(HORIZON_STEPS, 20), 2)
    y = np.tile([1800, 1900, 1700, 2000, 1920, 1650, 1990, 1500], 10)
    params = dict(**COMMON, depth=3, iterations=4)
    quant = CatBoostRegressor(**params, loss_function="MultiQuantile:alpha="+LEVELS)
    event = CatBoostClassifier(**params)
    bundle = dict(model=quant.fit(x, y-x.ramp), event=event.fit(x, y>=1836))
    calibrate(bundle, (x,y), (x,y))
    directory = tmp_path_factory.mktemp("candidate")
    key = release.stage(bundle, {}, directory)
    original = release.load_candidate
    monkeypatch.setattr(release, "load_candidate", lambda:original(directory))
    client = TestClient(api.app)
    request = sample()
    request["values_mw"][-5:] = [None]*5
    assert client.post("/v1/forecast", json=request).status_code == 422
    assert client.post("/v2/forecast", json=request).status_code == 503
    release.activate(key, directory)
    data = client.post("/v2/forecast", json=request).json()
    assert data["version"] == key and data["mode"] == "shadow_only"
    assert data["delay_minutes"] == 150 and len(data["forecasts"]) == 4
    for row in data["forecasts"]:
        assert (np.diff([row[k] for k in FIELDS]) >= 0).all()
        assert 0 <= row["risk"] <= 1
    request["values_mw"][-8:] = [None]*8
    assert client.post("/v2/forecast", json=request).status_code == 422
    monkeypatch.setattr(api, "DATABASE", directory/"missing.db")
    assert client.get("/v2/shadow").json()["status"] == "collector not started"
