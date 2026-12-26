"""Historical routing uses input vintages, not truth or later shadow forecasts."""
from contextlib import closing
import json
import sqlite3

import pandas as pd
import pytest

from src.ingestion.vintages import record
from src.models.demand_v2 import SLOT, ZONE
from src.v5 import collector, service
from src.v6 import gap_shadow, grid_signal, route_audit, trial

FIRST = pd.Timestamp("2026-12-15T11:00Z")  # 00:00 NZDT; target 06:00.
PLAN = trial.Plan(FIRST, "profile", "points")


@pytest.fixture
def db(tmp_path):
    (tmp_path/"plan.json").write_text(json.dumps(PLAN.fields()), encoding="utf8")
    with closing(service.open_pilot(tmp_path/"pilot.sqlite3")) as db:
        yield db


def attempt(db, issue, state="failed", reason="source:Timeout", seconds=90):
    end = issue-pd.Timedelta(seconds=seconds)
    db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES(?,?,?,?)",
               (issue.value, end.value, state, reason))
    return end


def source(db, issue, tail=18):
    seen = issue-trial.MARGIN
    day = seen.tz_convert(ZONE).normalize()
    start = day-pd.DateOffset(days=collector.FULL_DAYS)
    url = (f"{collector.URL}?DateFrom={start:%Y%m%d}&DateTo={day:%Y%m%d}"
           "&RegionType=ZONE&TimeScale=TP&Show=Gwh")
    index = pd.date_range(end=issue-(tail+1)*SLOT, periods=1500, freq=SLOT)
    record(db, pd.Series(1450., index=index), seen, b"report", url)


def grid(root, issue, plan=PLAN, state="unmatched", age=1, enabled=True):
    seen = issue-pd.Timedelta(minutes=1)
    data = dict(issue_utc=issue.isoformat(), state=state, finished_utc=seen.isoformat(),
                received_utc=seen.isoformat(), observed_utc=(seen-pd.Timedelta(minutes=age)).isoformat(),
                gz1_mean_mw=200., gz1_delta_mw=1., gz2_mean_mw=900., gz2_delta_mw=-2.)
    with closing(sqlite3.connect(root/grid_signal.FILE)) as side, side:
        side.execute("CREATE TABLE switches (id INTEGER PRIMARY KEY, at, enabled, plan, probe)")
        side.execute("CREATE TABLE signals (issue INTEGER PRIMARY KEY, finished, payload)")
        side.execute("INSERT INTO switches VALUES(1,?,?,?,NULL)",
                     ((issue-trial.MARGIN).value, int(enabled), gap_shadow.plan_id(plan)))
        side.execute("INSERT INTO signals VALUES(?,?,?)",
                     (issue.value, seen.value, json.dumps(data)))


def test_mixed_routes_count_once_per_elapsed_target_and_leave_ledgers_alone(tmp_path, db):
    with db:
        attempt(db, FIRST)  # Cold start: no earlier report.
    source(db, FIRST+SLOT)
    with db:
        attempt(db, FIRST+SLOT, "blocked", "stale_readings")
        attempt(db, FIRST+2*SLOT)  # Sensor arrives after the failure, still before the issue.
        attempt(db, FIRST+3*SLOT)
        attempt(db, FIRST+4*SLOT, reason="inference:ValueError")
        attempt(db, FIRST+6*SLOT, seconds=240)
        due = FIRST+6*SLOT
        done = attempt(db, due, "ready", "")
        item = dict(issue_utc=due.isoformat(), version=PLAN.version, status="ready")
        db.execute("INSERT INTO outlook VALUES(?,?,?,?,?)",
                   (due.value, done.value, done.value-1, "ready", json.dumps(item)))
    grid(tmp_path, FIRST+2*SLOT)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    data = route_audit.check(tmp_path, due)
    assert data["total"] == data["by_target_hour_nz"]["06"]
    assert data["total"] == dict(scheduled=7, eligible=1, gap_supported=1, outage_without_grid=1,
                                 outage_with_grid=1, outage_unsupported=1, unattempted=1, other=1)
    assert data["trial_credit"] == 0 and data["release"] == "hold"
    assert data["mode"] == "input_availability"
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert "p50" not in json.dumps(data, allow_nan=False)


def test_receipt_vintage_and_attempt_cutoff_do_not_leak(tmp_path, db):
    source(db, FIRST)
    with db:
        attempt(db, FIRST, seconds=230)
        attempt(db, FIRST, "review", "long_delay", seconds=120)
        attempt(db, FIRST+SLOT, seconds=0)  # Too late to use any cached input.
        attempt(db, FIRST+2*SLOT, seconds=-20)  # Invisible before completion.
    # Correct all the missing readings after the decision, but before the issue.
    record(db, pd.Series(1234., index=[FIRST-2*SLOT]), FIRST-pd.Timedelta(seconds=30),
           b"revision", "test")
    before = route_audit.check(tmp_path, FIRST-pd.Timedelta(seconds=1))
    assert before["total"]["scheduled"] == 0
    at = route_audit.check(tmp_path, FIRST+2*SLOT)["total"]
    assert at["scheduled"] == 3 and at["gap_supported"] == at["other"] == at["unattempted"] == 1
    assert route_audit.check(tmp_path, FIRST+3*SLOT)["total"]["other"] == 2


@pytest.mark.parametrize("sensor", ["absent", "empty", "source_failed", "different_slot"])
def test_no_grid_credit_for_missing_probe_failure_or_other_window(tmp_path, db, sensor):
    source(db, FIRST-SLOT)
    with db:
        attempt(db, FIRST)
    if sensor == "empty":
        with closing(sqlite3.connect(tmp_path/grid_signal.FILE)):
            pass
    elif sensor == "source_failed":
        grid(tmp_path, FIRST, state="source_failed")
    elif sensor == "different_slot":
        grid(tmp_path, FIRST+SLOT)
    counts = route_audit.check(tmp_path, FIRST+SLOT)["total"]
    assert counts["outage_without_grid"] == 1 and counts["outage_with_grid"] == 0


@pytest.mark.parametrize("kwargs,error", [
    (dict(plan=trial.Plan(FIRST, "other", PLAN.point_version)), "wrong_grid_plan"),
    (dict(age=16), "invalid_grid_measurement"),
    (dict(enabled=False), "unverified_grid_enrollment"),
])
def test_mismatched_disabled_or_stale_sensor_is_not_evidence(tmp_path, db, kwargs, error):
    grid(tmp_path, FIRST, **kwargs)
    with pytest.raises(ValueError, match=error):
        route_audit.check(tmp_path, FIRST)


def test_foreign_eligible_forecast_rejected_even_on_matching_calendar(tmp_path, db):
    with db:
        end = attempt(db, FIRST, "delayed", "")
        item = dict(issue_utc=FIRST.isoformat(), version=PLAN.version, status="delayed",
                    point_check="available", point_version="other")
        db.execute("INSERT INTO outlook VALUES(?,?,?,?,?)",
                   (FIRST.value, end.value, end.value-1, "delayed", json.dumps(item)))
    with pytest.raises(ValueError, match="wrong_profile_record"):
        route_audit.check(tmp_path, FIRST)


@pytest.mark.parametrize("midnight,expected", [("2026-04-04T11:00Z", 14), ("2026-09-26T12:00Z", 10)])
def test_target_clock_dst_and_calendar_end(tmp_path, db, midnight, expected, capsys, monkeypatch):
    start = pd.Timestamp(midnight)
    plan = trial.Plan(start-12*SLOT, PLAN.version, PLAN.point_version)
    monkeypatch.setattr(service, "now", lambda: plan.last)
    (tmp_path/"plan.json").write_text(json.dumps(plan.fields()), encoding="utf8")
    route_audit.main(["--root", str(tmp_path), "--as-of", (plan.first+15*SLOT).isoformat()])
    report = json.loads(capsys.readouterr().out)
    assert report["by_target_hour_nz"]["00"]["scheduled"] == expected
    assert report["total"]["unattempted"] == 16
    assert route_audit.check(tmp_path, plan.finish)["total"]["scheduled"] == trial.SLOTS
    with pytest.raises(ValueError, match="Timezone"):
        route_audit.check(tmp_path, "2026-09-26")


def test_cli_rejects_future_before_touching_ledger(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(service, "now", lambda: FIRST)
    with pytest.raises(SystemExit) as error:
        route_audit.main(["--root", str(tmp_path), "--as-of", (FIRST+SLOT).isoformat()])
    assert error.value.code == 2
    assert "Cutoff must not be in the future" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_recovered_receipt_or_out_of_support_delay_cannot_be_an_outage(tmp_path, db):
    source(db, FIRST, tail=39)
    with db:
        attempt(db, FIRST, "blocked", "stale_readings")
    source(db, FIRST+SLOT)
    with db:
        attempt(db, FIRST+SLOT)
    assert route_audit.check(tmp_path, FIRST+SLOT)["total"]["other"] == 2
