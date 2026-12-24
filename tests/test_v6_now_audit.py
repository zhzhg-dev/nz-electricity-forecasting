"""Retrospective EMI-only checks: isolated SQLite, artificial observations, no network."""
from contextlib import closing
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingestion.vintages import record
from src.models.demand_v2 import SLOT
from src.models.registry import HISTORY
from src.v5 import service
from src.v6 import now_audit, now_live, trial

DUE = pd.Timestamp("2026-12-24T10:30Z")  # 23:30 NZDT
M = trial.MARGIN
TICK = pd.Timedelta(1, "ns")
PLAN = trial.Plan(DUE, "model", "point")
LOCK = DUE+service.LABEL_AGE


@pytest.fixture
def db():
    with closing(service.open_pilot(Path(":memory:"))) as conn:
        conn.isolation_level = None
        yield conn


def attempt(db, issue, state, reason="", when=None):
    db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES(?,?,?,?)",
               (issue.value, (when or issue-TICK).value, state, reason))


def loads(issue, tail):
    grid = pd.date_range(end=issue-SLOT, periods=HISTORY, freq=SLOT)
    return pd.Series(1250.+np.arange(HISTORY)*.1, index=grid).iloc[:-tail]


def event(db, issue, seen, value):
    db.execute("INSERT INTO events VALUES(?,?,?)", ((issue-SLOT).value, seen.value, value))


def run(db, stamp):
    db.execute("PRAGMA query_only=ON")
    out = now_audit.audit(db, PLAN, stamp)
    assert out["mode"] == "retrospective_only" and out["trial_credit"] == 0
    assert sum(out["excluded"].values()) + out["paired"] == out["scheduled"]
    for groups in ("by_gap", "by_state"):
        for key in ("scheduled", "mature", "eligible", "paired"):
            assert sum(r[key] for r in out[groups].values()) == out[key]
    assert "private" not in json.dumps(out, allow_nan=False)
    return out


@pytest.mark.parametrize("tail,group", [(1, "1-7"), (7, "1-7"), (8, "8-12"), (12, "8-12"),
                                        (13, "13-24"), (24, "13-24"), (25, "25-36"), (36, "25-36")])
def test_same_as_live_grid_before_current_interval_and_label_revisions(db, tail, group):
    receipt = DUE-M
    s = loads(DUE, tail)
    record(db, s, receipt, b"private", "private")
    attempt(db, DUE, "blocked", when=receipt+TICK)
    current = dict(issue_utc=DUE.isoformat(), received_utc=receipt.isoformat(),
                   observed_utc=receipt.isoformat(), gz1_mean_mw=220., gz1_delta_mw=2.,
                   gz2_mean_mw=1000., gz2_delta_mw=5.)
    expected = now_live.estimate(db, [], current)
    # Incomplete observation reported early; a later snapshot revises all the input values.
    event(db, DUE, receipt, 5000.)
    record(db, s+600., receipt+2*TICK, b"later", "private")
    event(db, DUE, DUE, 1100.)
    event(db, DUE, LOCK, 1123.)
    event(db, DUE, LOCK+TICK, 3000.)
    assert run(db, LOCK-TICK)["mature"] == 0
    at = run(db, LOCK)
    assert at == run(db, LOCK+TICK)
    assert at["mature"] == at["paired"] == at["eligible"] == at["dates"] == 1
    assert at["by_gap"][group]["paired"] == 1
    assert at["prior_mae_mw"] == pytest.approx(abs(expected["prior_mw"]-1123.))
    assert at["seasonal_mae_mw"] == pytest.approx(abs(expected["seasonal_mw"]-1123.))
    assert at["paired_delta_mw"] == pytest.approx(at["prior_mae_mw"]-at["seasonal_mae_mw"])
    assert at["improvement_pct"] == pytest.approx(-100*at["paired_delta_mw"]/at["seasonal_mae_mw"])


def test_retries_and_no_attempts_cannot_reuse_old_windows(db):
    for n in range(7):
        issue = DUE+n*SLOT
        seen = issue-M
        record(db, loads(issue, 8), seen, str(n).encode(), "private")
        event(db, issue, issue, 1000.)
        if n == 0:  # Probe only
            continue
        if n in (1, 2, 3):
            attempt(db, issue, "failed", "source:ReadTimeout", seen+TICK)
        if n in (2, 3):
            if n == 3:
                record(db, loads(issue, 8), seen+2*TICK, b"recovered", "private")
            attempt(db, issue, "review", "long_delay")
        if n == 4:
            attempt(db, issue, "blocked", "stale_readings", issue)
        if n == 5:
            attempt(db, issue, "ready", "source:private")
        if n == 6:
            attempt(db, issue, "delayed", when=seen-TICK)
    out = run(db, LOCK+6*SLOT)
    assert out["mature"] == 7 and out["eligible"] == out["paired"] == 1
    assert out["by_state"]["review"]["paired"] == 1
    assert out["excluded"] == dict(no_attempt=1, failed_or_missed=2, no_receipt=2,
                                   late_completion=1, pending=336)


def test_retractions_missing_anchors_and_excessive_gap_not_imputed(db):
    s = loads(DUE, 7)
    record(db, s, DUE-M, b"snapshot", "private")
    attempt(db, DUE, "delayed")
    event(db, DUE, DUE+48*SLOT, 980.)
    event(db, DUE, LOCK, None)
    event(db, DUE, LOCK+TICK, 980.)
    second = DUE+SLOT
    next_series = loads(second, 8)
    next_series.loc[second-SLOT-336*np.arange(1, 5)*SLOT] = np.nan
    record(db, next_series, second-M, b"next", "private")
    attempt(db, second, "review")
    third = DUE+2*SLOT
    fragmented = loads(third, 8)
    fragmented.iloc[10:17] = np.nan
    record(db, fragmented, third-M, b"fragmented", "private")
    attempt(db, third, "blocked")
    out = run(db, LOCK+2*SLOT)
    assert out["eligible"] == 1 and out["paired"] == 0
    assert "prior_mae_mw" not in out
    assert out["excluded"] == dict(missing_label=1, missing_seasonal=1, fragmented_history=1, pending=336)


def test_closed_calendar_and_empty_input_gaps(db):
    record(db, loads(DUE, 37), DUE-M, b"stale", "private")
    attempt(db, DUE, "blocked")
    assert run(db, DUE-TICK)["scheduled"] == 0
    report = run(db, PLAN.finish+SLOT)
    assert report["scheduled"] == report["mature"] == trial.SLOTS
    assert report["excluded"]["unsupported_gap"] == report["by_gap"]["over_36"]["mature"] == 1


def test_cli_readonly_directory_no_raw_emission(tmp_path, monkeypatch, capsys):
    plan = trial.initialise(tmp_path, DUE-SLOT)
    assert plan.first == DUE
    ledger = tmp_path/"pilot.sqlite3"
    with closing(service.open_pilot(ledger)) as db:
        for due in (DUE, DUE+SLOT):
            snapshot = loads(due, 1)*0.+1250.
            record(db, snapshot, due-M, str(due).encode(), "private")
            with db:
                attempt(db, due, "ready")
                event(db, due, due+2*SLOT, 1250.)
    before = ledger.read_bytes()
    monkeypatch.setattr(service, "now", lambda: LOCK+SLOT)
    now_audit.main(["--root", str(tmp_path)])
    text = capsys.readouterr().out
    report = json.loads(text)
    assert "private" not in text and "2026-" not in text
    assert report["dates"] == report["paired"] == 2
    assert report["seasonal_mae_mw"] == 0 and report["improvement_pct"] is None
    assert before == ledger.read_bytes()
    assert {file.name for file in tmp_path.iterdir()} == {"plan.json", "pilot.sqlite3"}
