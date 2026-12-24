"""Synthetic snapshots: no network, model loading or operator ledger."""
from contextlib import closing
import json
from pathlib import Path

import pandas as pd
import pytest

from src.models.demand_v2 import SLOT
from src.v5.service import open_pilot
from src.v6.feed_audit import summarize
from src.v6.trial import MARGIN, Plan, SLOTS

FIRST = pd.Timestamp("2026-12-15T11:00Z")  # 00:00 NZDT, requested on the previous day.
PLAN = Plan(FIRST, "fixture", "fixture")


@pytest.fixture
def db():
    with closing(open_pilot(Path(":memory:"))) as conn:
        yield conn


def attempt(db, due, state, reason="", seconds=10):
    finished = due-MARGIN+pd.Timedelta(seconds=seconds)
    db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES(?,?,?,?)",
               (due.value, finished.value, state, reason))


def receipt(db, seen, *events):
    db.execute("INSERT INTO receipts(seen) VALUES(?)", (seen.value,))
    db.executemany("INSERT INTO events VALUES(?,?,?)",
                   [(s.value, seen.value, mw) for s, mw in events])


def test_recoveries_ages_and_unattempted_boundaries(db):
    attempt(db, FIRST, "failed", "source:ReadTimeout")
    receipt(db, FIRST-MARGIN+pd.Timedelta(seconds=60), (FIRST-2*SLOT, 1200))
    attempt(db, FIRST, "delayed", seconds=61)
    second = FIRST+SLOT
    attempt(db, second, "failed", "source:TemporaryReportError")
    receipt(db, second-MARGIN+pd.Timedelta(seconds=60), (FIRST-2*SLOT, None),
            (FIRST-13*SLOT, 1250))
    attempt(db, second, "blocked", "stale_readings", seconds=61)
    third = second+SLOT
    receipt(db, third-MARGIN, (third-8*SLOT, 1270))
    attempt(db, third, "review", "long_delay")
    for seconds in (10, 40, 110):
        attempt(db, third+SLOT, "failed", "source:ReadTimeout", seconds)
    out = summarize(db, PLAN, third+2*SLOT)
    assert out["scheduled"] == 5 and out["no_attempt"] == 1
    assert out["attempted"] == 4 and out["attempts"] == 8
    assert out["retried"] == 3 and out["retry_recovered"] == 2 and out["retry_eligible"] == 1
    assert out["failed"] == out["timeout_failed"] == 1 and out["timeout_attempts"] == 4
    assert out["eligible"] == out["blocked"] == out["review"] == 1
    assert out["receipts"] == 3
    # Ages 26, 205, 386: p95 interpolates 90% of the last gap.
    assert out["reading_age_min"] == dict(n=3, p50=205., p95=367.9, max=386.)
    assert out["by_nz_hour"]["00"]["scheduled"] == 2
    assert out["by_nz_hour"]["00"]["reading_age_min"]["p50"] == 206.
    assert out["by_nz_hour"]["23"]["scheduled"] == 0
    assert sum(h["scheduled"] for h in out["by_nz_hour"].values()) == 5
    json.dumps(out, allow_nan=False)


def test_no_future_receipts_probes_or_follow_up_credit(db):
    receipt(db, FIRST-2*MARGIN, (FIRST-2*SLOT, 1200))
    attempt(db, FIRST, "failed", "source:ReadTimeout")
    receipt(db, FIRST+SLOT-MARGIN)  # No durable attempt.
    receipt(db, FIRST+2*SLOT-MARGIN)
    attempt(db, FIRST+2*SLOT, "delayed")
    receipt(db, PLAN.last+SLOT-MARGIN)
    attempt(db, PLAN.last+SLOT, "ready")
    early = summarize(db, PLAN, FIRST-MARGIN)
    assert early["scheduled"] == early["attempts"] == 0
    before = summarize(db, PLAN, FIRST+2*SLOT-pd.Timedelta(seconds=1))
    assert before["scheduled"] == 2 and before["attempted"] == 1
    assert before["receipts"] == 0
    assert before["reading_age_min"] == dict(n=0, p50=None, p95=None, max=None)
    db.execute("PRAGMA query_only=ON")
    after = summarize(db, PLAN, PLAN.finish)
    assert after["scheduled"] == SLOTS and after["attempted"] == 2
    assert after["receipts"] == after["eligible"] == 1
    assert after["reading_age_min"]["p50"] == 85


def test_recent_windows_do_not_overlap_or_slide_during_follow_up(db):
    assert summarize(db, PLAN, FIRST-SLOT)["last_48"]["scheduled"] == 0
    for n in (0, 47, 48, 95):
        attempt(db, FIRST+n*SLOT, "failed", "source:ReadTimeout")
    out = summarize(db, PLAN, FIRST+95*SLOT)
    for key in ("last_48", "previous_48"):
        assert out[key]["scheduled"] == 48
        assert out[key]["timeout_failed"] == 2 and out[key]["no_attempt"] == 46
    shifted = summarize(db, PLAN, FIRST+96*SLOT)
    assert shifted["last_48"]["timeout_failed"] == 1
    assert shifted["previous_48"]["timeout_failed"] == 2
    assert summarize(db, PLAN, PLAN.finish)["window_end_utc"] == PLAN.last.isoformat()


def test_as_of_complete_intervals_null_retraction_and_reinstatement(db):
    receipt(db, FIRST-MARGIN, (FIRST-2*SLOT, 1000), (FIRST-SLOT, 1500))
    attempt(db, FIRST, "delayed")
    receipt(db, FIRST+SLOT-MARGIN, (FIRST-SLOT, None), (FIRST-2*SLOT, None))
    attempt(db, FIRST+SLOT, "blocked")
    receipt(db, FIRST+2*SLOT-MARGIN, (FIRST-SLOT, 1500))
    attempt(db, FIRST+2*SLOT, "delayed")
    out = summarize(db, PLAN, FIRST+2*SLOT)
    assert out["receipts"] == 3
    # No age for the retracted reading; in-progress periods are not observations.
    assert out["reading_age_min"] == dict(n=2, p50=40., p95=53.5, max=55.)
    assert out["by_nz_hour"]["00"]["reading_age_min"]["max"] == 25


def test_late_attempt_visible_only_after_completion(db):
    receipt(db, FIRST+pd.Timedelta(seconds=3), (FIRST-2*SLOT, 1200))
    attempt(db, FIRST, "missed", "source_deadline", seconds=310)
    assert summarize(db, PLAN, FIRST)["attempted"] == 0
    out = summarize(db, PLAN, FIRST+pd.Timedelta(seconds=11))
    assert out["attempted"] == out["failed"] == 1
    assert out["receipts"] == 0


def test_repeated_local_hour_keeps_both_utc_intervals(db):
    start = pd.Timestamp("2026-04-04T13:00Z")  # NZDT 02:00 then NZST 02:00.
    plan = Plan(start, "fixture", "fixture")
    out = summarize(db, plan, start+3*SLOT)
    assert out["by_nz_hour"]["02"]["scheduled"] == out["scheduled"] == 4
