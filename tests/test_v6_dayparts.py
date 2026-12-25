"""Official daypart metrics, with synthetic immutable ledgers and no network."""
from contextlib import closing
import json
from pathlib import Path

import pandas as pd
import pytest

from src.models.demand_v2 import SLOT
from src.v5 import service
from src.v6 import dayparts, trial

FIRST = pd.Timestamp("2026-12-15T11:00Z")  # 00:00 NZDT
PLAN = trial.Plan(FIRST, "fixture", "points")


@pytest.fixture
def db():
    with closing(service.open_pilot(Path(":memory:"))) as handle:
        yield handle


def attempt(db, issue, state, seconds=30):
    end = issue-trial.MARGIN+pd.Timedelta(seconds=seconds)
    reason = "source:ReadTimeout" if state == "failed" else ""
    db.execute("INSERT INTO attempts(issue, finished, state, reason) VALUES(?,?,?,?)",
               (issue.value, end.value, state, reason))
    if state != "failed":
        db.execute("INSERT INTO receipts(seen) VALUES(?)", (end.value-1,))


def forecast(db, issue, mw, status="ready", version="model"):
    row = dict(target_start_utc=(issue+12*SLOT).isoformat(), p05=mw-10, p50=mw,
               p95=mw+10, risk=0.1, seasonal_mw=mw-5)
    payload = dict(version=version, tail_slots=1, forecasts=[None]*12+[row])
    db.execute("INSERT INTO outlook VALUES(?,?,?,?,?)",
               (issue.value, issue.value-1, issue.value-2, status, json.dumps(payload)))


def actual(db, issue, value, ns=0):
    db.execute("INSERT INTO events VALUES(?,?,?)",
               ((issue+12*SLOT).value, (issue+trial.LOCK).value+ns, value))


def test_empty_trial_reports_undefined_rates_without_writing(db):
    db.execute("PRAGMA query_only=ON")
    data = dayparts.summarize(db, PLAN, FIRST-trial.MARGIN)
    json.dumps(data, allow_nan=False)
    for block in (data["by_issue"], data["by_target"]):
        assert block["first_utc"] is block["last_utc"] is None
        assert list(block["bands"]) == ["00", "06", "12", "18"]
        assert all(row == block["total"] for row in block["bands"].values())
    assert data["by_issue"]["total"]["eligible_fraction"] is None
    assert data["by_target"]["total"]["paired_fraction"] is None


def test_issue_denominator_retains_absences_and_only_final_outcome(db):
    attempt(db, FIRST, "ready")  # Falls out of the trailing window.
    attempt(db, FIRST+SLOT, "failed")
    attempt(db, FIRST+SLOT, "delayed", seconds=60)
    attempt(db, FIRST+12*SLOT, "review")
    attempt(db, FIRST+24*SLOT, "blocked")
    attempt(db, FIRST+36*SLOT, "failed")
    result = dayparts.summarize(db, PLAN, FIRST+432*SLOT)["by_issue"]
    assert result["first_utc"] == (FIRST+SLOT).isoformat()
    assert result["total"] == dict(scheduled=432, attempted=4, no_attempt=428, receipts=3,
                                   failed=1, blocked=1, review=1, eligible=1,
                                   eligible_fraction=1/432, dates=10)
    for start, key in zip(("00", "06", "12", "18"), ("eligible", "review", "blocked", "failed")):
        band = result["bands"][start]
        assert band["scheduled"] == 108 and band[key] == 1
    final = dayparts.summarize(db, PLAN, PLAN.finish)["by_issue"]
    assert final["last_utc"] == PLAN.last.isoformat()
    assert final["total"]["no_attempt"] == 432


def test_lock_retractions_review_and_missing_labels(db):
    for i, state in enumerate(("ready", "ready", "review", "ready")):
        forecast(db, FIRST+i*SLOT, 1000, state)
    actual(db, FIRST, 1003)
    actual(db, FIRST, 1500, 1)  # Post-lock revisions cannot change the score.
    actual(db, FIRST+SLOT, 1000, -1)
    actual(db, FIRST+SLOT, None)
    actual(db, FIRST+2*SLOT, 1000)
    actual(db, FIRST+3*SLOT, 1000, 1)
    early = dayparts.summarize(db, PLAN, FIRST+trial.LOCK-pd.Timedelta("1ns"))
    assert early["by_target"]["total"]["matured"] == 0
    result = dayparts.summarize(db, PLAN, FIRST+trial.LOCK+3*SLOT)["by_target"]
    assert result["first_utc"] == (FIRST+12*SLOT).isoformat()
    assert result["bands"]["06"] == result["total"]
    assert result["total"] == dict(dates=1, matured=4, paired=1, paired_dates=1,
                                   paired_fraction=.25, median_mae_mw=3, seasonal_mae_mw=8,
                                   covered=1, coverage=1., high_n=0)


def test_weighted_scores_separate_noncontiguous_days_and_versions(db):
    for offset, actual_mw in [(0, 999), (1, 1001), (12, 1006), (48, 1031)]:
        due = FIRST+offset*SLOT
        forecast(db, due, 1000, status="delayed", version="new" if offset == 48 else "base")
        actual(db, due, actual_mw)
    forecast(db, FIRST+13*SLOT, 2000)
    actual(db, FIRST+13*SLOT, 2000)
    db.execute("PRAGMA query_only=ON")
    data = dayparts.summarize(db, PLAN, FIRST+48*SLOT+trial.LOCK)["by_target"]
    morning, noon, night = (data["bands"][h] for h in ("06", "12", "18"))
    assert morning["paired_dates"] == 2 and morning["paired"] == 3
    assert morning["median_mae_mw"] == 11 and morning["coverage"] == 2/3
    assert noon["paired_dates"] == 1 and noon["high_n"] == 1
    assert night["matured"] == 12 and night["paired_fraction"] == 0
    assert night["median_mae_mw"] is night["coverage"] is None
    total = data["total"]
    assert total["dates"] == total["paired_dates"] == 2
    assert total["matured"] == 49 and total["paired"] == 5
    assert total["median_mae_mw"] == 39/5 and total["covered"] == 4
    assert total["seasonal_mae_mw"] == (4+6+11+36+5)/5


@pytest.mark.parametrize(("midnight", "slots"), [
    ("2026-04-04T11:00Z", 14),  # Repeated 02:00 and 02:30.
    ("2026-09-26T12:00Z", 10),  # Skipped 02:00 and 02:30.
])
def test_elapsed_slots_across_dst(db, midnight, slots):
    start = pd.Timestamp(midnight)
    plan = trial.Plan(start-12*SLOT, "model", "points")
    # Advance beyond 06:00 even on the 25-hour day, for both clocks.
    end = start+15*SLOT
    for section, key, stamp in [("by_issue", "scheduled", end),
                                ("by_target", "matured", end-12*SLOT+trial.LOCK)]:
        data = dayparts.summarize(db, plan, stamp)[section]
        assert data["bands"]["00"][key] == slots
        assert sum(row[key] for row in data["bands"].values()) == data["total"][key]
