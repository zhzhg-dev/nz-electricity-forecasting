"""Fixed boundaries, irreversible losses and privacy of the read-only checkpoint."""
from contextlib import closing
import json

import pandas as pd
import pytest

from src.models.demand_v2 import SLOT
from src.v5 import service
from src.v6 import phase_check, trial


FIRST = pd.Timestamp("2026-12-15T09:30Z")
PLAN = trial.Plan(FIRST, "test", "test")


def _report(elapsed, eligible, matured, paired):
    return dict(**PLAN.fields(), phase="field", as_of_utc=(FIRST+(elapsed-1)*SLOT).isoformat(),
                delivery=dict(scheduled=elapsed, eligible=eligible), matured=matured, paired=paired)


def test_gate_rounding_and_missing_labels_are_independent():
    # 99% of 1440 requires 1426 deliveries, while 95% requires 1368 pairs.
    report = _report(700, 686, 351, 293)
    result = phase_check.summarize(report, mature_eligible=351)
    assert result["on_time"]["required"] == result["on_time"]["maximum"] == 1426
    assert result["final_paired"]["required"] == result["final_paired"]["maximum"] == 1368
    assert result["release"] == "hold" and not result["diagnostic_only"]
    report["paired"] -= 1
    fewer = phase_check.summarize(report, mature_eligible=351)
    assert fewer["diagnostic_only"] and fewer["final_paired"]["shortfall"] == 1
    assert fewer["on_time"]["attainable"]
    assert fewer["missing_locked_labels"] == 59
    assert phase_check.summarize(report)["missing_locked_labels"] is None
    report["delivery"]["eligible"] -= 1
    assert phase_check.summarize(report)["on_time"]["shortfall"] == 1


def test_bare_report_cannot_pair_ineligible_or_locked_outcomes():
    result = phase_check.summarize(_report(486, 135, 137, 37))
    assert result["diagnostic_only"] and result["remaining"] == 954
    assert result["final_paired"]["maximum"] == result["on_time"]["maximum"] == 1089
    assert phase_check.summarize(_report(700, 700, 351, 0))["final_paired"]["maximum"] == 1089
    with pytest.raises(ValueError, match="inconsistent_trial_counts"):
        phase_check.summarize(_report(12, 0, 1, 1))
    with pytest.raises(ValueError, match="inconsistent_mature_eligible"):
        phase_check.summarize(_report(700, 700, 351, 1), mature_eligible=350)


def test_empty_missing_and_fixed_calendar(tmp_path):
    assert phase_check.check(tmp_path) == {"phase": "not_started", "release": "hold"}
    assert not list(tmp_path.iterdir())
    with closing(service.open_pilot(tmp_path/"pilot.sqlite3")):
        pass
    with pytest.raises(ValueError, match="missing_trial_plan"):
        phase_check.check(tmp_path)
    (tmp_path/"plan.json").write_text(json.dumps(PLAN.fields()), encoding="utf-8")
    early = phase_check.check(tmp_path, FIRST-trial.MARGIN)
    assert early["elapsed"] == 0 and early["remaining"] == 1440
    assert not early["diagnostic_only"]
    assert early["calendar"] == dict(
        last_issue_nz="2027-01-14T22:00:00+13:00",
        first_uncovered_issue_nz="2027-01-14T22:30:00+13:00",
        first_uncovered_issue_window_opens_nz="2027-01-14T22:25:00+13:00",
        final_lock_nz="2027-01-22T04:30:00+13:00",
        first_uncovered_observation_nz="2027-01-22T05:00:00+13:00",
        first_uncovered_observation_window_opens_nz="2027-01-22T04:55:00+13:00")
    follow_up = phase_check.check(tmp_path, PLAN.last)
    assert follow_up["phase"] == "follow_up" and follow_up["remaining"] == 0
    assert follow_up["diagnostic_only"] and follow_up["final_paired"]["maximum"] == 0
    done = phase_check.check(tmp_path, PLAN.finish+SLOT)
    assert done["phase"] == "finished" and done["release"] == "hold"
    assert done["elapsed"] == done["matured"] == 1440
    assert done["calendar"] == early["calendar"]


def test_cli_locked_label_retraction_and_no_backfill(tmp_path, capsys, monkeypatch):
    (tmp_path/"plan.json").write_text(json.dumps(PLAN.fields()), encoding="utf-8")
    with closing(service.open_pilot(tmp_path/"pilot.sqlite3")) as db:
        for offset, state in enumerate(("ready", "delayed", "review", "ready")):
            issue = FIRST+offset*SLOT
            target = issue+12*SLOT
            lock = issue+trial.LOCK
            prediction = dict(target_start_utc=target.isoformat(), p05=1440., p50=1450.,
                              p95=1460., seasonal_mw=1420., risk=0.04)
            payload = json.dumps(dict(forecasts=[None]*12+[prediction], tail_slots=2, version="v1"))
            db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES(?,?,?,?)",
                       (issue.value, issue.value-1, state, "ok"))
            db.execute("INSERT INTO outlook VALUES(?,?,?,?,?)",
                       (issue.value, issue.value-1, issue.value-2, state, payload))
            db.execute("INSERT INTO events VALUES(?,?,?)", (target.value, lock.value-1, 1452.))
            if offset == 1:
                db.execute("INSERT INTO events VALUES(?,?,NULL)", (target.value, lock.value))
                db.execute("INSERT INTO events VALUES(?,?,?)", (target.value, lock.value+1, 1449.))
        db.commit()

    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    now = FIRST+trial.LOCK+2*SLOT
    monkeypatch.setattr(service, "now", lambda: now)
    phase_check.main(["--root", str(tmp_path)])
    out = json.loads(capsys.readouterr().out)
    assert out["matured"] == 3 and out["eligible"] == 3 and out["paired"] == 1
    assert out["missing_locked_labels"] == 1
    # One matured pair, one pending eligible forecast and all remaining opportunities.
    assert out["final_paired"]["maximum"] == 2+out["remaining"]
    assert out["on_time"]["maximum"] == 3+out["remaining"]
    assert "version" not in out and "forecasts" not in json.dumps(out)
    ended = phase_check.check(tmp_path, PLAN.finish)
    assert ended["paired"] == ended["final_paired"]["maximum"] == 2
    assert ended["missing_locked_labels"] == 1
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
