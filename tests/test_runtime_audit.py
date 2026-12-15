"""No network, production database or real clock required."""
from contextlib import closing
import json

import pandas as pd
import pytest

from src.models.demand_v2 import SLOT
from src.runtime.audit import audit
from src.v5.service import open_pilot, read_pilot


# Include the NZ daylight-saving change while counting elapsed UTC periods.
START = pd.Timestamp("2026-09-24 01:30", tz="Pacific/Auckland")
EARLY = pd.Timedelta(minutes=5)


@pytest.fixture
def ledger(tmp_path):
    with closing(open_pilot(tmp_path/"fixture.sqlite3")) as db:
        yield db


def attempt(db, n, state="ready", *, offset=-EARLY, tail=1):
    issue = START+n*SLOT
    finished = issue+offset
    db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES(?,?,?,?)",
               (issue.value, finished.value, state, "fixture"))
    if state in {"ready", "delayed", "review"}:
        payload = json.dumps(dict(tail_slots=tail, reading_age_min=30*tail-5))
        db.execute("INSERT INTO outlook VALUES(?,?,?,?,?)",
                   (issue.value, finished.value, finished.value, state, payload))


def test_no_empty_rates_or_future_peeking(ledger):
    attempt(ledger, 0)
    report = audit(ledger, START-SLOT)
    assert report["state"] == "not_started" and report["next_action"] == "start_local_trial"
    ahead = audit(ledger, START-EARLY)
    assert ahead["state"] == "warming_up" and ahead["scheduled"] == 0
    assert ahead["first_due_utc"] is ahead["last_due_utc"] is ahead["eligible_rate"] is None
    assert ahead["eligible_per_attempt"] is ahead["no_attempt_rate"] is None
    assert ahead["reading_age_min"] == dict(n=0, p50=None, p95=None)
    json.dumps(ahead, allow_nan=False)
    with pytest.raises(ValueError, match="Timezone"):
        audit(ledger, START.tz_localize(None))
    for bad in (0, 366, 1.5, True):
        with pytest.raises(ValueError, match="whole days"):
            audit(ledger, START, bad)


def test_retry_streaks_and_age_denominator(ledger, tmp_path):
    attempt(ledger, 0, "failed", offset=-2*EARLY)
    attempt(ledger, 0)
    attempt(ledger, 1, "blocked")
    attempt(ledger, 1, "review", offset=-EARLY/2, tail=9)
    attempt(ledger, 4, "blocked")
    attempt(ledger, 5, "missed", offset=EARLY)
    attempt(ledger, 6, "delayed", tail=5)  # not due yet
    ledger.commit()
    with closing(read_pilot(tmp_path/"fixture.sqlite3")) as db:
        assert audit(db, START+5*SLOT)["no_attempt"] == 3
        result = audit(db, START+6*SLOT-EARLY)
    assert result["scheduled"] == 6 and result["attempted"] == 4
    assert result["no_attempt"] == result["undelivered"] == 2
    assert result["review"] == result["blocked_inputs"] == result["eligible"] == 1
    assert result["no_attempt_rate"] == 2/6
    assert result["eligible_rate"] == 1/6 and result["eligible_per_attempt"] == .25
    assert result["longest_ineligible_slots"] == 5 and result["longest_no_attempt_slots"] == 2
    assert result["tail_slots"] == dict(n=2, p50=5, p95=8.6)
    assert result["reading_age_min"] == dict(n=2, p50=145, p95=253)
    assert result["state"] == "warming_up" and result["next_action"] == "finish_local_trial"
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("state, next_action", [
    ("review", "check_input_feed"), ("blocked", "check_input_feed"),
    ("failed", "check_failed_runs"), ("ready", "keep_local"),
    (None, "check_schedule_or_host"),
])
def test_full_week_rolls_forward(ledger, state, next_action):
    attempt(ledger, 0)
    if state:
        for i in range(1, 337):
            attempt(ledger, i, state, tail=11 if state == "review" else 1)
    report = audit(ledger, START+336*SLOT)
    assert report["first_due_utc"] == (START+SLOT).tz_convert("UTC").isoformat()
    assert report["state"] == "full_window" and report["scheduled"] == report["window_slots"] == 336
    assert report["next_action"] == next_action
    if state is None:
        assert report["no_attempt"] == report["longest_no_attempt_slots"] == 336
        assert report["eligible_per_attempt"] is None
        assert report["reading_age_min"]["n"] == 0
    if state == "review":
        assert report["review"] == 336 and not report["eligible"]
    json.dumps(report, allow_nan=False)
