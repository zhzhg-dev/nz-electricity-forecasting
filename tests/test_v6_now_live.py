"""Synthetic-only checks for the real-time shadow. No network or private trial."""
from contextlib import closing
import json

import numpy as np
import pandas as pd
import pytest

from src.ingestion.vintages import record
from src.models.demand_v2 import SLOT
from src.models.registry import HISTORY, SOURCE, digest
from src.v5 import service
from src.v6 import long_gap, now_live, nowcast

DUE = pd.Timestamp("2026-12-24T10:30Z")
START = DUE-pd.Timedelta(minutes=5)


def reading(issue, z):
    stamp = issue-pd.Timedelta(minutes=5)
    return dict(issue_utc=issue.isoformat(), received_utc=stamp.isoformat(),
                observed_utc=stamp.isoformat(), finished_utc=stamp.isoformat(),
                gz1_mean_mw=250.+z, gz2_mean_mw=1000.+z, gz1_delta_mw=1., gz2_delta_mw=-4.)


def series():
    return pd.Series(1250.+np.sin(np.arange(HISTORY+20)*.1)*125.,
                     index=pd.date_range(end=DUE+12*SLOT, periods=HISTORY+20, freq=SLOT))


@pytest.mark.parametrize("tail", [1, 7, 8, 18, 36])
def test_visible_history_parity_and_no_future_or_revision_leakage(tail, tmp_path):
    s = series()
    i = s.index.get_loc(DUE)
    x, base = nowcast.design(s, i, tail)
    future = s.copy()
    future.iloc[i-tail:] = 4000.
    u, v = nowcast.design(future, i, tail)
    np.testing.assert_array_equal(x, u)
    np.testing.assert_array_equal(base, v)
    assert x[0, 3] == pytest.approx(s.iloc[i-tail-1])
    meta = json.loads(nowcast.ARTIFACT.with_suffix(".json").read_bytes())
    assert meta["source_sha256"] == digest(SOURCE.read_bytes())
    version, model = nowcast.load()
    assert version == meta["sha256"]
    with closing(service.open_pilot(tmp_path/"trial.sqlite3")) as db:
        record(db, s.iloc[:i-tail], START, b"first", "test")
        record(db, future, DUE+16*SLOT, b"revision", "test")
        out = now_live.estimate(db, [], reading(DUE, 10))
    assert out["prior_mw"] == pytest.approx(nowcast.predict(model, x, base)[0])
    assert out["state"] == "warming_up" and out["train_n"] == 0
    assert pd.Timestamp(out["target_start_utc"]) == DUE-SLOT
    assert out["tail_slots"] == tail and "augmented_mw" not in out


def test_sensor_fit_only_uses_locked_cases_and_cannot_change_control(tmp_path):
    version, model = nowcast.load()
    item = dict(reading(DUE, 38), version=long_gap.load()[0], p50=1350.,
                target_start_utc=(DUE+12*SLOT).isoformat(), tail_slots=18)
    previous = []
    with closing(service.open_pilot(tmp_path/"test.sqlite3")) as db:
        issues = pd.date_range(end=DUE-service.LABEL_AGE-SLOT, periods=96, freq="2h")
        for k, issue in enumerate(issues):
            z = (k*19)%101-50.
            saved = dict(version=version, model_id=nowcast.MODEL_ID, prior_mw=1250.,
                         tail_slots=18, state="warming_up", target_start_utc=(issue-SLOT).isoformat())
            previous.append(dict(reading(issue, z), nowcast=saved))
            record(db, pd.Series([1250.+z], index=[issue-SLOT]), issue+service.LABEL_AGE,
                   f"sample{k}".encode(), "test")
        # Keep the current visible origin fixed; prior labels are older than the hidden tail.
        s = series().loc[:DUE-19*SLOT]
        record(db, s, START, b"today", "test")
        cold = now_live.estimate(db, previous[:-1], item)
        assert cold["train_n"] == 95 and cold["state"] == "warming_up"
        out = now_live.estimate(db, previous, item)
        assert out["state"] == "predicted" and out["train_n"] == 96 and out["train_days"] >= 7
        varied = now_live.estimate(db, previous[::-1], dict(item, gz1_mean_mw=210., gz2_mean_mw=960.))
        assert varied["fit_sha256"] == out["fit_sha256"]
        for name in ("prior_mw", "control_mw", "control_6h_mw"):
            assert varied[name] == out[name]
        assert out["augmented_mw"] > varied["augmented_mw"]
        assert out["augmented_6h_mw"] > varied["augmented_6h_mw"]
        assert out["augmented_6h_mw"] == pytest.approx(nowcast.adjust(
            model, 18, out["prior_mw"], out["augmented_mw"], item["p50"]))
        with pytest.raises(ValueError, match="duplicate"):
            now_live.estimate(db, previous*2, item)


def test_correction_is_bounded_and_unphysical_inputs_rejected():
    _, model = nowcast.load()
    assert nowcast.adjust(model, 24, 1000., 10_000., 1200.) == pytest.approx(
        1200.+nowcast.LIMIT_MW*model["gain"][1])
    with pytest.raises(ValueError):
        nowcast.adjust(model, 4, 1500., 1200., 1000.)
    with pytest.raises(ValueError):
        nowcast.adjust(model, 12, 1500., np.nan, 1000.)
