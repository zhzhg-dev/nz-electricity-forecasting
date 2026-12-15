"""V5 release, pilot and deadline contracts. No network activity."""
from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.config import PATHS
from src.ingestion.vintages import record
from src.models.demand_v2 import SLOT, boundary
from src.models.forward import history
from src.v5 import service, profile
from src.v5.collector import next_start

ISSUE = boundary("2026-08-07")+3*SLOT
CUTOFF = ISSUE-pd.Timedelta(minutes=5)


@pytest.fixture(scope="module")
def s():
    return history(PATHS.root/"data/snapshots")


@pytest.mark.parametrize("tail,state", [(1,"ready"),(5,"delayed"),(7,"delayed"),
                                        (8,"review"),(12,"review"),(13,"blocked")])
def test_delivery_mask_and_late_slots(s,tail,state):
    x = profile.request_window(s,CUTOFF)
    assert np.isnan(x.iloc[-1])
    x.iloc[-tail:] = np.nan
    result = service.advisory(x, CUTOFF)
    assert (result["planned_slots"],result["late_slots"]) == (1,tail-1)
    assert result["status"] == state
    if state == "blocked":
        assert not result["forecasts"]
        return
    f = pd.DataFrame(result["forecasts"])
    assert (np.diff(f[list(profile.FIELDS)],axis=1)>=0).all()
    assert len(f)==49 and f.risk.between(0,1).all()
    assert pd.Timestamp(f.target_start_utc.iloc[-1]) == ISSUE+48*SLOT
    assert ("nhits_mw" in f) == (tail <= 7)
    if tail <= 7:
        assert f.loc[f.nhits_mw.notna(),"horizon_hours"].tolist() == [.5,1.,6.,24.]


def test_asof_no_lookahead_and_release_parity(s):
    j = s.index.get_loc(ISSUE)
    earlier = s.copy()
    earlier.iloc[j-5:] = 99999
    for data in (s,earlier):
        x = profile.request_window(data,CUTOFF)
        x.iloc[-5:] = np.nan
        a = profile.forecast(x,CUTOFF)
        expected = pd.read_csv(PATHS.reports/"v5_primary.csv.gz",parse_dates=["issue_utc"])
        ref = expected.loc[expected.issue_utc == ISSUE].iloc[0]
        row = a["forecasts"][12]
        for name in [*profile.FIELDS,"risk"]:
            assert row[name] == pytest.approx(ref[name],abs=1e-6)
    with pytest.raises(ValueError,match="unfinished"):
        profile.forecast(s.iloc[j-1345:j],CUTOFF)


def received(s, tail=1):
    part = s.loc[ISSUE-1345*SLOT:ISSUE-(tail+1)*SLOT]
    return lambda db: record(db, part, CUTOFF, b"receipt", "fixture")


def test_issuance_immutable_and_matured_score(s,tmp_path):
    with closing(service.open_pilot(tmp_path/"pilot.db")) as db:
        assert service.status(db, CUTOFF)["state"] == "not_started"
        assert service.observe(db,received(s),lambda:CUTOFF)["status"] == "ready"
        assert service.observe(db,received(s),lambda:CUTOFF)["status"] == "duplicate"
        assert service.status(db,CUTOFF)["scheduled"] == 0
        assert service.status(db,ISSUE)["on_time"] == 1
        with pytest.raises(sqlite3.IntegrityError,match="Immutable"):
            with db:
                db.execute("UPDATE outlook SET status='review'")
        assert service.latest(db, CUTOFF)["status"] == "ready"
        assert service.latest(db, ISSUE+SLOT) is None
        target = ISSUE+12*SLOT
        lock = target+SLOT+pd.Timedelta(days=7)
        truth = s.loc[[target]]
        assert service.status(db,lock-pd.Timedelta(seconds=1))["matured"] == 0
        record(db, truth, lock, b"truth", "fixture")
        first = service.status(db,lock)
        assert first["matured"] == first["paired"] == 1
        metric = first["by_version"][0]
        forecast = service.latest(db, ISSUE)["forecasts"][12]
        high = int(truth.iloc[0] >= profile.PEAK)
        assert metric["brier"] == pytest.approx((forecast["risk"]-high)**2)
        for warn, key in [(forecast["risk"] >= .2,"warning"),(forecast["seasonal_mw"] >= profile.PEAK,"seasonal")]:
            assert metric[key+"_loss_4_to_1"] == (0 if warn == high else 4 if high else 1)
        record(db, truth+100, lock+SLOT, b"revised", "fixture")
        later = service.status(db,lock+SLOT)
        assert later["by_version"] == first["by_version"]
        assert later["paired_fraction"] == .5 and later["release"] == "hold"
        assert later["eligible"] == 1 and later["on_time"] < .01
        month = service.status(db,lock+1439*SLOT)
        assert month["matured"] == month["scheduled"] == 1440
        assert month["paired"] == 1 and month["eligible"] == 0


@pytest.mark.parametrize("tail,state",[(9,"review"),(13,"blocked")])
def test_late_source_never_counts_as_eligible(s,tmp_path,tail,state):
    with closing(service.open_pilot(tmp_path/"pilot.db")) as db:
        assert service.observe(db,received(s,tail),lambda:CUTOFF)["status"] == state
        assert bool(service.latest(db,ISSUE)) == (state=="review")
        report = service.status(db,ISSUE)
        assert not report["eligible"] and report["alerts"]


def test_missed_deadline(s,tmp_path):
    assert next_start(ISSUE) == CUTOFF+SLOT
    with closing(service.open_pilot(tmp_path/"pilot.db")) as db:
        clock = iter([CUTOFF,CUTOFF,ISSUE+SLOT]).__next__
        assert service.observe(db,received(s),clock)["reason"] == "forecast_deadline"
        assert not service.latest(db, ISSUE+SLOT)
        assert service.status(db, ISSUE+SLOT)["attempts"] == {"missed":1}


def test_api_replay_and_no_side_effects(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from src.api import app
    from src.v5.smoke import verify, request_body

    path = tmp_path/"pilot.db"
    monkeypatch.setattr(service, "DATABASE", path)
    with TestClient(app) as client:
        verify(client)
        jan = request_body()
        first = boundary("2026-01-01")
        jan.update(issue_utc=first.isoformat(),history_start_utc=(first-1345*SLOT).isoformat(),
                   cutoff_utc=(first-pd.Timedelta(minutes=5)).isoformat())
        assert client.post("/v3/outlook",json=jan).status_code == 200
        body = request_body()
        body["values_mw"][-1] = 1000.
        assert client.post("/v3/outlook",json=body).status_code == 422
        assert client.get("/v3/readiness").json()["state"] == "not_started"
        assert client.get("/v3/latest").status_code == 503
        assert not path.exists()


def test_navigation_and_review(monkeypatch,tmp_path):
    from streamlit.testing.v1 import AppTest
    from app import interface
    # A long-lived worker may retain the V4 chart module on a hot deployment.
    monkeypatch.setattr(interface, "shell", lambda: "Forecast comparison", raising=False)
    monkeypatch.setattr(service, "DATABASE", tmp_path/"pilot.db")
    app = AppTest.from_file(str(PATHS.root/"app/streamlit_app.py"),default_timeout=45).run()
    assert not app.exception
    assert app.radio[0].value == "Outlook"
    app.selectbox[2].set_value(10).run()
    assert not app.exception
    assert "N-HiTS" not in app.dataframe[0].value.columns
    for page in ("Network","Weather","Storage","Service"):
        app.radio[0].set_value(page).run()
        assert not app.exception and app.query_params["view"] == [page.lower()]
