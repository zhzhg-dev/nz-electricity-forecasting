"""Read-only diagnostics over synthetic attempts, never the operator's trial."""
from contextlib import closing
import json

import pandas as pd
import pytest

from src.models.demand_v2 import SLOT
from src.v5.service import open_pilot
from src.v6.transport_audit import summarize
from src.v6.trial import MARGIN, Plan


T = pd.Timestamp("2026-12-24 10:30Z")
PLAN = Plan(T, "fake", "fake")
SECOND = pd.Timedelta(seconds=1)


@pytest.fixture
def db(tmp_path):
    with closing(open_pilot(tmp_path/"fixture.db")) as db:
        yield db


def attempt(db, issue, n=1, state="failed", reason="source:ReadTimeout", ms=45000, failure=None):
    ts = issue-MARGIN+60*n*SECOND
    db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES(?,?,?,?)",
               (issue.value, ts.value, state, reason))
    meta = dict(route="all" if n == 2 else "wholesale", days=9 if n == 3 else 32,
                elapsed_ms=ms, failure=failure)
    event = dict(transport=meta, at_utc=ts.isoformat(), attempt=n)
    if state == "failed":
        event.update(event="failed", due_utc=issue.isoformat(), error=reason.split(":")[1])
    else:
        event.update(event="issue_attempt", issue_utc=issue.isoformat(), status=state, reason=reason)
    return event


def log(root, *events):
    (root/"activity.jsonl").write_bytes(b"".join(json.dumps(e).encode()+b"\n" for e in events))


def test_retry_recovery_and_durable_outage_streak(tmp_path, db):
    events = []
    for j in range(3):
        issue = T+j*SLOT
        events.append(attempt(db, issue, failure="read", ms=45000+j))
        events.append(attempt(db, issue, 2, failure="body"))
        if j == 0:
            events.append(attempt(db, issue, 3, "blocked", "stale_readings", 1600))
            seen = issue-MARGIN+179*SECOND
            db.execute("INSERT INTO receipts(seen) VALUES(?)", (seen.value,))
        else:
            events.append(attempt(db, issue, 3, failure="budget"))
    log(tmp_path, *events, events[0])
    db.execute("PRAGMA query_only=ON")
    report = summarize(tmp_path, db, PLAN, T+2*SLOT)
    assert report["scheduled"] == report["attempted"] == 3
    assert report["consecutive_source_failures"] == report["source_failed"] == 2
    assert report["attempts"] == report["logged_attempts"] == 9
    assert report["timeout_attempts"] == 8
    assert report["failure_types"] == {"read": 3, "body": 3, "budget": 2}
    assert report["receipts"] == report["retry_recovered"] == 1  # still blocked
    assert report["last_receipt_utc"] == seen.isoformat()
    first, second, third = report["by_route"]
    assert first["elapsed_p50_ms"] == 45001 and first["attempt"] == 1
    assert second["route"] == "all" and second["attempts"] == 3
    assert third["days"] == 9 and third["receipts"] == 1 and third["source_failed"] == 2
    one = summarize(tmp_path, db, PLAN, T+2*SLOT, slots=1)
    assert one["consecutive_source_failures"] == 1 and one["last_receipt_utc"] is None
    later = summarize(tmp_path, db, PLAN, T+3*SLOT)
    assert later["consecutive_source_failures"] == 0 and later["no_attempt"] == 1


def test_legacy_gaps_invalid_conflicts_and_partial_lines(tmp_path, db):
    a = attempt(db, T)
    b = attempt(db, T+SLOT)
    c = attempt(db, T+2*SLOT, failure="private URL")
    d = attempt(db, T+3*SLOT)
    now = T+3*SLOT
    assert summarize(tmp_path, db, PLAN, now)["unlogged_attempts"] == 4
    log(tmp_path, a, dict(a, transport=dict(a["transport"], elapsed_ms=1)),
        dict(b, attempt=2), dict(b, at_utc=now.isoformat()), dict(b, error="wrong"),
        dict(b, transport=dict(b["transport"], route="private URL")), c,
        dict(d, event="source_probe"), [], None, dict(a, transport=None))
    with (tmp_path/"activity.jsonl").open("ab") as stream:
        stream.write(b"invalid\n\xff\n"+json.dumps(d).encode())  # unfinished last line
    out = summarize(tmp_path, db, PLAN, now)
    assert out["consecutive_source_failures"] == out["attempts"] == 4
    assert out["logged_attempts"] == 1 and out["unlogged_attempts"] == 3
    assert out["failure_types"] == {"unspecified_timeout": 4}
    assert "private" not in json.dumps(out, allow_nan=False)


def test_pin_range_and_exclude_probes_in_progress_late_followup(tmp_path, db):
    for issue in (T-SLOT, T, T+SLOT, PLAN.last, PLAN.last+SLOT):
        attempt(db, issue)
    for seen in (T-2*MARGIN, T-MARGIN+SECOND, T+SLOT-MARGIN):
        db.execute("INSERT INTO receipts(seen) VALUES(?)", (seen.value,))
    db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES(?,?,?,?)",
               ((T+2*SLOT).value, (T+2*SLOT+SECOND).value, "missed", "source_deadline"))
    assert summarize(tmp_path, db, PLAN, T-SECOND)["scheduled"] == 0
    before = summarize(tmp_path, db, PLAN, T+SLOT-SECOND)
    assert before["attempts"] == 1 and before["receipts"] == 0
    assert summarize(tmp_path, db, PLAN, T+3*SLOT)["attempts"] == 2
    after = summarize(tmp_path, db, PLAN, PLAN.finish)
    assert after["scheduled"] == 48 and after["attempts"] == 1
    with pytest.raises(ValueError):
        summarize(tmp_path, db, PLAN, T, slots=0)
