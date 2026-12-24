"""Isolated scheduled replay: no real trial, public service or system clock."""
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from src.ingestion.vintages import record
from src.v6 import gap_shadow, grid_signal as grid, trial

DUE = pd.Timestamp("2026-12-24T10:30Z")
SLOT = trial.SLOT


@pytest.fixture
def rig(tmp_path, monkeypatch):
    plan = trial.initialise(tmp_path, DUE-SLOT)
    r = SimpleNamespace(root=tmp_path, plan=plan, now=DUE-2*trial.MARGIN, calls=0)
    r.clock = lambda: r.now

    def fetch(clock):
        t = clock()
        r.calls += 1
        return dict(observed_utc=t.floor("5min").isoformat(), received_utc=t.isoformat(),
                    source_sha256="fixture", gz1_mean_mw=200., gz1_delta_mw=5.,
                    gz2_mean_mw=800., gz2_delta_mw=-8.)

    monkeypatch.setattr(grid.transpower, "fetch", fetch)
    monkeypatch.setattr(trial.service, "now", r.clock)
    with closing(trial.service.open_pilot(tmp_path/"pilot.sqlite3")) as db:
        r.db = db
        r.capture = lambda due=DUE: grid.capture(tmp_path, db, plan, due, r.clock)
        r.status = lambda: grid.status(tmp_path, db, plan, r.now)
        yield r


def run_once(rig, monkeypatch, due=DUE):
    def ingest(conn, **kwargs):
        idx = pd.date_range(end=due-18*SLOT, periods=1345, freq=SLOT)
        return record(conn, pd.Series(1500., index=idx), rig.clock(), b"emi", "test")

    rig.now = due-trial.MARGIN
    monkeypatch.setattr(trial.collector, "ingest", ingest)
    monkeypatch.setattr(trial, "windows", lambda *args: iter([due]))
    trial.collect(rig.root, rig.db, rig.plan, probe=False)
    rig.now = due


def test_probe_never_trains_and_primary_stays_independent(rig, monkeypatch):
    r = rig
    assert r.status()["mode"] == "off"
    assert grid.configure(r.root, r.plan, True, r.clock) == "on"
    assert r.status()["windows"] == 0 and r.calls == 1
    run_once(r, monkeypatch)
    status = r.status()
    assert status["windows"] == status["accepted"] == status["matched"] == 1
    assert status["latest"]["train_n"] == 0
    assert status["latest"]["state"] == "warming_up"
    assert status["latest"]["nowcast"]["state"] == "warming_up"
    assert status["latest"]["nowcast"]["seasonal_mw"] == 1500.
    assert status["nowcast"]["absent"] == 0
    assert next(iter(status["nowcast"]["by_version"].values()))["baseline"]["eligible"] == 1
    original = gap_shadow.status(r.root, r.db, r.plan, r.now)["latest"]
    assert original["p50"] == status["latest"]["p50"]
    assert r.db.execute("SELECT state FROM attempts").fetchall() == [("blocked",)]
    assert not r.db.execute("SELECT 1 FROM outlook").fetchall()
    r.now = DUE-pd.Timedelta(minutes=2)
    assert r.capture() is None and r.calls == 2
    with closing(sqlite3.connect(r.root/grid.FILE)) as db:
        with pytest.raises(sqlite3.IntegrityError, match="Immutable"):
            db.execute("DELETE FROM signals")
    with pytest.raises(ValueError, match="wrong_grid_plan"):
        grid.status(r.root, r.db, trial.Plan(DUE, "different", "point"), DUE)


def test_optional_current_interval_error_cannot_erase_grid_match(rig, monkeypatch):
    grid.configure(rig.root, rig.plan, True, rig.clock)

    def error(*args):
        raise ValueError("private detail")

    monkeypatch.setattr(grid.now_live, "estimate", error)
    run_once(rig, monkeypatch)
    status = rig.status()
    assert status["matched"] == 1 and status["nowcast"]["unavailable"] == 1
    assert status["latest"]["state"] == "warming_up"
    assert "private detail" not in json.dumps(status)
    assert rig.calls == 2


def test_direct_failure_preserves_receipt_and_closing_estimate(rig, monkeypatch):
    grid.configure(rig.root, rig.plan, True, rig.clock)

    def fail(*args):
        raise RuntimeError("not for the operator log")

    monkeypatch.setattr(grid.grid_model, "fit_pair", fail)
    run_once(rig, monkeypatch)
    status = rig.status()
    assert status["accepted"] == status["matched"] == 1
    assert status["latest"]["state"] == "fit_failed"
    assert status["latest"]["nowcast"]["state"] == "warming_up"
    assert status["evidence"]["excluded"] == {"direct_failed": 1}
    assert not status["evidence"]["training"]["direct"]
    assert "not for the operator log" not in json.dumps(status)
    assert rig.db.execute("SELECT state FROM attempts").fetchall() == [("blocked",)]


def test_source_failure_logs_no_private_text_and_never_retries_primary(rig, monkeypatch):
    r = rig
    grid.configure(r.root, r.plan, True, r.clock)

    def fail(clock):
        raise TimeoutError("sensitive-url")

    monkeypatch.setattr(grid.transpower, "fetch", fail)
    run_once(r, monkeypatch)
    assert r.status()["failed"] == 1 and r.status()["matched"] == 0
    assert "sensitive-url" not in json.dumps(r.status())
    assert r.db.execute("SELECT count(*) FROM attempts").fetchone() == (1,)
    assert gap_shadow.status(r.root, r.db, r.plan, r.now)["total"] == 1
    assert r.status()["latest"]["error"] == "TimeoutError"


def test_stop_expiry_opt_out_and_missing_windows(rig):
    r = rig
    assert r.capture() is None and not (r.root/grid.FILE).exists()
    grid.configure(r.root, r.plan, True, r.clock)
    r.now = DUE-trial.MARGIN
    (r.root/"STOP").touch()
    assert r.capture() is None
    (r.root/"STOP").unlink()
    r.now = DUE-pd.Timedelta(seconds=10)
    assert r.capture() is None
    r.now = DUE+SLOT-trial.MARGIN
    assert r.capture(DUE+SLOT) == "unmatched"
    r.now = DUE+SLOT
    assert r.status()["missed"] == 1 and r.status()["scheduled"] == 2
    assert grid.configure(r.root, r.plan, False, r.clock) == "off"
    r.now = DUE+2*SLOT-trial.MARGIN
    assert r.capture(DUE+2*SLOT) is None
    r.now = r.plan.last+SLOT-trial.MARGIN
    assert r.capture(r.plan.last+SLOT) is None
    assert r.calls == 2 and r.status()["scheduled"] == 2


def test_stale_start_late_finish_and_future_activation(rig, monkeypatch):
    r = rig
    grid.configure(r.root, r.plan, True, r.clock)
    r.now = DUE-trial.MARGIN
    actual = grid.transpower.fetch

    def slow(clock):
        item = actual(clock)
        r.now = DUE
        return item

    monkeypatch.setattr(grid.transpower, "fetch", slow)
    assert r.capture() == "missed" and r.status()["windows"] == 0
    assert r.status()["missed"] == 1
    r.now = DUE+SLOT-pd.Timedelta(minutes=3)
    grid.configure(r.root, r.plan, False, r.clock)
    monkeypatch.setattr(grid.transpower, "fetch", actual)
    grid.configure(r.root, r.plan, True, r.clock)
    assert r.capture(DUE+SLOT) is None


def test_paired_ledger_only_scores_label_at_own_lock(rig):
    r = rig
    row = dict(issue_utc=DUE.isoformat(), state="predicted", p50=1100.,
               augmented_mw=1040., control_mw=1050.)
    end = DUE+gap_shadow.LOCK
    idx = [DUE+12*SLOT]
    for when, mw in [(end, 1020.), (end+SLOT, 1400.)]:
        record(r.db, pd.Series([mw], index=idx), when, str(mw).encode(), "test")
    assert grid._metrics(r.db, [row], end-SLOT)["paired"] == 0
    out = grid._metrics(r.db, [row], end+SLOT)
    assert out["paired"] == 1 and out["dates"] == 1
    assert out["long_gap_mae_mw"] == 80
    assert out["paired_delta_mw"] == -10
