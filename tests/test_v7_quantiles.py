"""Synthetic quantile backtests; no downloads, mutable models or production snapshots."""
import json

import numpy as np
import pandas as pd
import pytest

from src.v7 import quantiles as q


@pytest.fixture
def panel():
    issues = pd.date_range(q.MONTHS[0]-pd.Timedelta(days=10), q.MONTHS[-1]-13*q.SLOT,
                           freq=q.SLOT)
    x = pd.DataFrame({"id": np.arange(len(issues))})
    return issues, x, 1000.+x.id.to_numpy()/100, np.full(len(x), 1000.)


def test_monthly_embargo_and_future_poison(panel, monkeypatch):
    t, x, y, base = panel
    calls = []

    def fake(train, residual, test):
        calls.append((train[:, 0].astype(int), test[:, 0].astype(int)))
        return np.tile(residual.mean()+np.array([-1., 0., 1.]), (len(test), 1))

    monkeypatch.setattr(q, "_fit_predict", fake)
    before = q.predict(t, x, y, base)
    assert len(calls) == 11 and len(before) == 16020
    for month, (train, test) in enumerate(calls):
        cutoff = q.MONTHS[month]-pd.Timedelta(minutes=5)
        locked = t+pd.Timedelta(hours=6.5, days=7) <= cutoff
        np.testing.assert_array_equal(train, np.flatnonzero(locked))
        assert t[test[0]] == q.MONTHS[month]
    # Change every label not available at the July fit. July must stay unchanged;
    # August can use the first part of the poisoned set once its labels mature.
    y[calls[6][0][-1]+1:] += 100.
    after = q.predict(t, x.set_index(t), y, base)
    pd.testing.assert_frame_equal(before.loc[before.index < q.MONTHS[7]],
                                  after.loc[after.index < q.MONTHS[7]])
    assert after.loc[q.MONTHS[7], "p50"] > before.loc[q.MONTHS[7], "p50"]


def test_rearranges_crossings_and_clips_negative_demand(panel, monkeypatch):
    monkeypatch.setattr(q, "_fit_predict",
                        lambda x, y, z: np.tile([5., -1010., 2.], (len(z), 1)))
    out = q.predict(*panel)
    assert out.columns.tolist() == ["p05", "p50", "p95"]
    assert (out.to_numpy() == [0., 1002., 1005.]).all()
    assert out.attrs["crossings"] == len(out)
    json.dumps(out.attrs, allow_nan=False)


def test_rejects_missing_labels_and_misaligned_windows(panel):
    t, x, y, base = panel
    start = t.searchsorted(q.MONTHS[0])
    with pytest.raises(ValueError, match="Insufficient"):
        q.predict(t[start:], x.iloc[start:].reset_index(drop=True), y[start:], base[start:])
    with pytest.raises(ValueError, match="Incomplete"):
        q.predict(t[:-1], x.iloc[:-1], y[:-1], base[:-1])
    with pytest.raises(ValueError, match="Misaligned"):
        q.predict(t, x.iloc[::-1], y, base)
    with pytest.raises(ValueError, match="UTC"):
        q.predict(t.tz_localize(None), x, y, base)
    with pytest.raises(ValueError, match="finite"):
        q.predict(t, x, y, base * np.inf)


def test_cpu_multi_quantile_smoke(monkeypatch):
    pytest.importorskip("catboost")
    monkeypatch.setitem(q.PARAMS, "iterations", 3)
    x = np.arange(64.)[:, None]
    prediction = q._fit_predict(x, np.sin(x[:, 0]), x[:2])
    assert prediction.shape == (2, 3) and np.isfinite(prediction).all()
