"""Pre-deadline long-gap records cannot turn replay or revised labels into field evidence."""
from contextlib import closing
import json
import sqlite3

import pandas as pd
import pytest

from src.v6 import gap_evidence as audit, gap_shadow as side, trial

SLOT = trial.SLOT
FIRST = pd.Timestamp("2026-12-24T11:00Z")  # 06:00 on Christmas morning, NZDT


@pytest.fixture
def ledger(tmp_path):
    plan = trial.initialise(tmp_path, FIRST-SLOT)
    with closing(trial.service.open_pilot(tmp_path/"pilot.sqlite3")) as db:
        def add(due=FIRST, version="A", **changes):
            received = due-trial.MARGIN
            finished = received+pd.Timedelta(seconds=10)
            item = dict(plan_sha256=side.plan_id(plan), version=version, tail_slots=18,
                        mode="shadow_only", primary_state="blocked", source_sha256="original",
                        issue_utc=due.isoformat(), received_utc=received.isoformat(),
                        last_end_utc=(due-18*SLOT).isoformat(),
                        target_start_utc=(due+12*SLOT).isoformat(),
                        p05=900, p50=1000, p95=1100, seasonal_mw=1100)
            item.update(changes)
            with db:
                db.execute("INSERT INTO receipts VALUES(?, 'original', 'fixture')", (received.value,))
                db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES(?,?,'blocked',?)",
                           (due.value, received.value, "stale_readings"))
            with closing(sqlite3.connect(tmp_path/side.FILE)) as con, con:
                con.execute("CREATE TABLE IF NOT EXISTS estimates "
                            "(issue INTEGER PRIMARY KEY,finished INTEGER,payload TEXT)")
                con.execute("INSERT INTO estimates VALUES(?,?,?)",
                            (due.value, finished.value, json.dumps(item)))
            return finished

        def label(due, mw, offset=0):
            with db:
                db.execute("INSERT INTO events VALUES(?,?,?)",
                           ((due+12*SLOT).value, (due+side.LOCK).value+offset, mw))

        yield add, label


def test_pending_cutoff_and_no_ledger_or_replay(tmp_path, ledger, monkeypatch):
    add, label = ledger
    assert audit.check(tmp_path, FIRST)["by_version"] == {}
    assert not (tmp_path/side.FILE).exists()
    finished = add()
    label(FIRST, 1000, -1)
    monkeypatch.setattr(side, "candidate", lambda *a: pytest.fail("must never reconstruct a forecast"))
    assert audit.check(tmp_path, finished-pd.Timedelta(1))["recorded"] == 0
    result = audit.check(tmp_path, finished)
    assert result["trial_credit"] == 0 and result["release"] == "hold"
    band = result["by_version"]["A"]["by_target_hour_nz"]["06"]
    assert band["pending"] == 1 and band["mature"] == 0
    assert band["next_lock_nz"] == "2027-01-01T06:30:00+13:00"
    before = audit.check(tmp_path, FIRST+side.LOCK-pd.Timedelta(1))
    assert "mae_mw" not in before["by_version"]["A"]["total"]
    json.dumps(before, allow_nan=False)


def test_exact_lock_retractions_and_independent_versions(tmp_path, ledger):
    add, label = ledger
    add()
    add(FIRST+SLOT)
    add(FIRST+2*SLOT, version="B")
    label(FIRST, 900)
    label(FIRST, 2000, 1)  # after lock
    label(FIRST+SLOT, 1060, -1)
    label(FIRST+SLOT, None)
    label(FIRST+SLOT, 1010, 1)
    label(FIRST+2*SLOT, 1000, -trial.service.LABEL_AGE.value-1)  # before target end
    result = audit.check(tmp_path, FIRST+side.LOCK+2*SLOT)
    version = result["by_version"]["A"]["total"]
    assert version["paired"] == version["missing_locked_label"] == 1
    assert version["next_lock_nz"] is None and version["coverage"] == 1
    assert version["mae_mw"] == 100 and version["seasonal_mae_mw"] == 200
    assert version["mean_width_mw"] == 200
    assert version["model_minus_seasonal"]["omit_date_delta_mw"] == {}
    assert result["by_version"]["B"]["total"]["missing_locked_label"] == 1
    assert "mae_mw" not in result["by_version"]["B"]["total"]
    report = trial.report(tmp_path, trial.load_plan(tmp_path), FIRST+side.LOCK+2*SLOT, hourly=True)
    assert report["long_gap"]["by_version"]["B"]["paired"] == 0
    assert report["long_gap"]["evidence"] == result
    assert report["paired"] == 0


def test_future_cutoff_rejected_before_ledger_access(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.service, "now", lambda: FIRST)
    with pytest.raises(SystemExit) as exc:
        audit.main(["--root", str(tmp_path), "--as-of", (FIRST+SLOT).isoformat()])
    assert exc.value.code == 2 and not list(tmp_path.iterdir())


def test_date_balance_can_reverse_a_slot_advantage(tmp_path, ledger):
    add, label = ledger
    for i, mw in [(0, 1020), (1, 1020), (48, 1100)]:
        due = FIRST+i*SLOT
        add(due)
        label(due, mw)
    rows = audit.check(tmp_path, FIRST+side.LOCK+48*SLOT)["by_version"]["A"]
    assert rows["total"] == rows["by_target_hour_nz"]["06"]
    assert rows["total"]["paired_dates"] == 2
    delta = rows["total"]["model_minus_seasonal"]
    assert delta["delta_mw"] == pytest.approx(-20/3)
    assert delta["equal_date_delta_mw"] == 20
    assert delta["omit_date_delta_mw"] == {"2026-12-25": 100, "2026-12-26": -60}


@pytest.mark.parametrize("change,match", [
    ({"primary_state": "review"}, "unmatched_gap_attempt"),
    ({"source_sha256": "replacement"}, "unmatched_gap_receipt"),
    ({"mode": "replay"}, "invalid_gap_record"),
    ({"plan_sha256": "another"}, "wrong_shadow_plan"),
    ({"received_utc": FIRST.isoformat()}, "invalid_shadow_timing"),
    ({"tail_slots": 19}, "invalid_gap_record"),
    ({"target_start_utc": FIRST.isoformat()}, "invalid_gap_record"),
    ({"p50": float("nan")}, "invalid_gap_points"),
    ({"p05": 1070}, "invalid_gap_points"),
])
def test_wrong_provenance_is_not_scored(tmp_path, ledger, change, match):
    add, _ = ledger
    add(**change)
    with pytest.raises(ValueError, match=match):
        audit.check(tmp_path, FIRST+side.LOCK)
    report = trial.report(tmp_path, trial.load_plan(tmp_path), FIRST, hourly=True)
    assert report["long_gap"]["mode"] == "unavailable"
    assert report["delivery"]["eligible"] == 0
    with closing(trial.service.read_pilot(tmp_path/"pilot.sqlite3")) as db:
        with pytest.raises(ValueError, match=match):
            side.status(tmp_path, db, trial.load_plan(tmp_path), FIRST)
