"""Isolated append-only ledgers; no network, live clock or operator data."""
from contextlib import closing
import json

import pandas as pd
import pytest

from src.ingestion.vintages import record
from src.models.demand_v2 import SLOT
from src.models.registry import HISTORY
from src.v5 import collector, service
from src.v6 import grid_model, outage, outage_replay, trial

DUE = pd.Timestamp("2026-12-24T10:30Z")  # 23:30 NZDT
PLAN = trial.Plan(DUE, "fixture", "fixture")
LOCK = DUE+grid_model.LOCK
NS = pd.Timedelta(1, "ns")


@pytest.fixture
def db(tmp_path):
    with closing(service.open_pilot(tmp_path/"pilot.sqlite3")) as db:
        db.isolation_level = None
        yield db


def attempt(db, t, state="failed", reason="source:ReadTimeout", finish=None):
    db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES(?,?,?,?)",
               (t.value, (finish or t-NS).value, state, reason))


def event(db, t, mw, offset=0*NS):
    db.execute("INSERT INTO events(slot,seen,mw) VALUES(?,?,?)",
               ((t+grid_model.LEAD).value, (t+grid_model.LOCK+offset).value, mw))


def report(db, stamp):
    db.execute("PRAGMA query_only=ON")
    db.execute("BEGIN")
    try:
        result = outage_replay.summarize(db, PLAN, stamp)
        assert result["trial_credit"] == 0 and result["mode"] == "retrospective_only"
        assert result["failures"] == result["mature"]+result["pending"]
        assert result["mature"] == result["available"]+result["withheld"]
        assert result["available"] == result["paired"]+result["missing_label"]
        return result
    finally:
        db.rollback()


def test_final_failure_only_and_no_receipt_anywhere_in_window(db, monkeypatch):
    calls = []

    def cached(connection, issue, cutoff):
        assert connection is db
        calls.append((issue, cutoff))
        return dict(state="withheld", reason="no_receipt")

    monkeypatch.setattr(outage, "cached", cached)
    attempt(db, DUE-SLOT)
    attempt(db, DUE+NS)
    attempt(db, PLAN.last+SLOT)
    attempt(db, DUE, finish=DUE-trial.MARGIN)
    attempt(db, DUE, reason="source:TemporaryReportError")
    attempt(db, DUE+SLOT, finish=DUE+SLOT-trial.MARGIN)
    for i, (state, reason) in enumerate([("blocked", "stale_readings"), ("failed", "source:ValueError"),
                                         ("missed", "source:ReadTimeout"), ("failed", "inference:Timeout"),
                                         ("ready", "")], start=2):
        t = DUE+i*SLOT
        attempt(db, t)
        attempt(db, t, state, reason)  # same finish, larger id
    attempt(db, DUE+7*SLOT, finish=DUE+7*SLOT)
    attempt(db, DUE+8*SLOT, finish=DUE+8*SLOT-trial.MARGIN-NS)
    for i, delta in ((9, trial.MARGIN), (10, NS)):
        t = DUE+i*SLOT
        attempt(db, t, finish=t-trial.MARGIN)
        db.execute("INSERT INTO receipts(seen) VALUES(?)", ((t-delta).value,))
    result = report(db, PLAN.finish+SLOT)
    assert calls == [(DUE, DUE-NS), (DUE+SLOT, DUE+SLOT-trial.MARGIN)]
    assert result["failures"] == 2 and result["withheld_reasons"] == {"no_receipt": 2}
    assert "mae_mw" not in result


def test_pending_no_model_at_all_and_locked_metrics(db, monkeypatch):
    calls = []

    def cached(_, issue, cutoff):
        calls.append(issue)
        return dict(state="available", p05=990., p50=1000., p95=1010., seasonal_mw=1050.,
                    receipt_utc="private", source="private")

    monkeypatch.setattr(outage, "cached", cached)
    for k in range(4):
        attempt(db, DUE+k*SLOT)
    event(db, DUE, 990.)  # inclusive lower bound
    event(db, DUE, 9000., NS)
    event(db, DUE+SLOT, 1020.)
    event(db, DUE+2*SLOT, 1010., -NS)
    event(db, DUE+2*SLOT, None)
    event(db, DUE+3*SLOT, 1000., NS)
    assert report(db, DUE-NS)["failures"] == 0
    assert report(db, DUE)["pending"] == 1
    assert report(db, LOCK-NS)["pending"] == 4 and not calls
    assert report(db, LOCK)["paired"] == 1 and calls == [DUE]
    result = report(db, LOCK+4*SLOT)
    assert result["paired"] == result["dates"] == result["missing_label"] == 2
    assert result["mae_mw"] == 15 and result["seasonal_mae_mw"] == 45
    assert result["coverage"] == .5 and result["paired_delta_mw"] == -30
    assert "private" not in json.dumps(result, allow_nan=False)


def test_true_cached_model_cannot_see_later_receipt_and_cli_is_read_only(db, tmp_path, monkeypatch, capsys):
    series = pd.Series(1250., index=pd.date_range(end=DUE-19*SLOT, periods=HISTORY, freq=SLOT))
    url = (collector.URL+"?DateFrom=20261122&DateTo=20261224&RegionType=ZONE&TimeScale=TP&Show=Gwh")
    record(db, series, DUE-SLOT, b"private", url)
    attempt(db, DUE)
    expected = outage.cached(db, DUE, DUE-NS)
    assert expected["state"] == "available"
    record(db, series+600., DUE, b"later", url)  # after cutoff, not an in-window receipt
    event(db, DUE, 1300.)
    (tmp_path/"plan.json").write_text(json.dumps(PLAN.fields()))
    snapshot = (tmp_path/"pilot.sqlite3").read_bytes()
    monkeypatch.setattr(service, "now", lambda: LOCK)
    outage_replay.main(["--root", str(tmp_path)])
    result = json.loads(capsys.readouterr().out)
    assert result["paired"] == 1 and result["mae_mw"] == pytest.approx(abs(expected["p50"]-1300.))
    assert result["seasonal_mae_mw"] == 50.
    assert (tmp_path/"pilot.sqlite3").read_bytes() == snapshot
