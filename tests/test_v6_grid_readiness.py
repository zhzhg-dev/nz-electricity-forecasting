"""The preparation report sees only recorded, time-eligible grid inputs."""
from contextlib import closing
import json
import sqlite3

import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, ZONE
from src.v5 import service
from src.v6 import grid_model, grid_readiness, now_live, nowcast

DUE = pd.Timestamp("2026-12-25 00:00", tz=ZONE).tz_convert("UTC")
NS = pd.Timedelta(1, "ns")
DIRECT = grid_model.MODEL_ID+":long"
CURRENT = nowcast.MODEL_ID+":now"


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE events(slot INTEGER, seen INTEGER, mw REAL, PRIMARY KEY(slot,seen))")
        yield conn


def case(issue=DUE):
    now = dict(model_id=nowcast.MODEL_ID, version="now", state="warming_up", tail_slots=16,
               target_start_utc=(issue-SLOT).isoformat(), prior_mw=1320.)
    return dict(model_id=grid_model.MODEL_ID, version="long", state="warming_up", tail_slots=16,
                target_start_utc=(issue+grid_model.LEAD).isoformat(), p50=1400.,
                issue_utc=issue.isoformat(), finished_utc=(issue-pd.Timedelta(minutes=2)).isoformat(),
                received_utc=(issue-pd.Timedelta(minutes=3)).isoformat(),
                observed_utc=(issue-pd.Timedelta(minutes=5)).isoformat(),
                gz1_mean_mw=100., gz1_delta_mw=10., gz2_mean_mw=700., gz2_delta_mw=10.,
                nowcast=now)


def event(db, slot, seen, value):
    db.execute("INSERT INTO events VALUES (?,?,?)", (slot.value, seen.value, value))


def test_own_locks_nulls_late_revisions_and_aggregate_output(db):
    now, six = DUE+service.LABEL_AGE, DUE+grid_model.LOCK
    event(db, DUE-SLOT, now, 0.)
    event(db, DUE-SLOT, now+NS, None)
    event(db, DUE+12*SLOT, six-NS, 1300.)
    event(db, DUE+12*SLOT, six, None)
    event(db, DUE+12*SLOT, six+NS, 1290.)
    db.execute("PRAGMA query_only=ON")
    row = case()
    assert grid_readiness.summarize(db, [row], DUE-SLOT) == dict(direct={}, current={})
    before = grid_readiness.summarize(db, [row], now-NS)
    assert before["current"][CURRENT]["next_lock_utc"] == now.isoformat()
    out = grid_readiness.summarize(db, [row], now)
    assert out["direct"][DIRECT] == dict(
        candidates=1, pending=1, mature=0, trainable=0, missing_label=0, train_days=0,
        remaining_pairs=96, remaining_days=7, ready=False, next_lock_utc=six.isoformat(),
        earliest_ready_utc_from_existing=None)
    assert out["current"][CURRENT]["trainable"] == 1
    assert "gz1" not in json.dumps(out, allow_nan=False)
    after = grid_readiness.summarize(db, [row], six+NS)
    assert after["direct"][DIRECT]["missing_label"] == 1
    assert after["direct"][DIRECT]["next_lock_utc"] is None
    assert after["current"] == out["current"]


def test_distinct_nz_dates_and_no_cross_version_pooling(db):
    rows = [case(DUE+i*SLOT) for i in range(-1, 5)]
    rows[1]["state"] = "predicted"
    rows[2]["version"] = "other"
    rows[2].pop("nowcast")
    rows[3]["nowcast"] = {"state": "unavailable"}
    rows[4]["state"] = "unmatched"
    rows[4].pop("version")
    rows[4]["nowcast"]["version"] = "other"
    rows[5] = {k: rows[5][k] for k in ("issue_utc", "finished_utc")}
    rows[5]["state"] = "source_failed"
    for i in range(-1, 5):
        t = DUE+i*SLOT
        event(db, t-SLOT, t, 1100.)
        event(db, t+12*SLOT, t+13*SLOT, 1200.)
    out = grid_readiness.summarize(db, rows, DUE+grid_model.LOCK+5*SLOT)
    assert out["direct"][DIRECT]["trainable"] == 3
    assert out["direct"][grid_model.MODEL_ID+":other"]["trainable"] == 1
    assert out["current"][CURRENT]["trainable"] == 2
    assert out["current"][nowcast.MODEL_ID+":other"]["trainable"] == 1
    assert out["current"][CURRENT]["train_days"] == 2  # same UTC date


def test_failed_direct_fit_is_not_a_training_row_but_nowcast_survives(db):
    row = dict(case(), state="fit_failed")
    event(db, DUE-SLOT, DUE, 1100.)
    event(db, DUE+12*SLOT, DUE+13*SLOT, 1200.)
    out = grid_readiness.summarize(db, [row], DUE+grid_model.LOCK)
    assert out["direct"] == {}
    assert out["current"][CURRENT]["trainable"] == 1


def test_gate_matches_actual_fits_and_never_projects_unseen_receipts(db):
    # Enough slots in six days; day seven still required.
    issues = [DUE+d*48*SLOT+j*SLOT for d in range(6) for j in range(16)]
    issues.append(DUE+6*48*SLOT)
    rows = [case(t) for t in issues]
    for t in issues:
        event(db, t-SLOT, t, 1000.)
        event(db, t+12*SLOT, t+13*SLOT+NS, 1000.)
    six = issues[-1]+grid_model.LOCK
    earlier = grid_readiness.summarize(db, rows[:-1], six)["direct"][DIRECT]
    assert earlier["remaining_pairs"] == 0 and earlier["remaining_days"] == 1
    assert not earlier["ready"] and earlier["earliest_ready_utc_from_existing"] is None
    out = grid_readiness.summarize(db, rows[::-1], six-NS)
    assert out["direct"][DIRECT]["earliest_ready_utc_from_existing"] == six.isoformat()
    assert out["current"][CURRENT]["ready"] and not out["direct"][DIRECT]["ready"]

    today = case(six+SLOT)
    cutoff = pd.Timestamp(today["received_utc"])
    now_live._fit(db, rows, today, cutoff)
    direct = grid_model.fit_pair(db, rows, today, cutoff)
    report = grid_readiness.summarize(db, rows, cutoff)
    for item, stats in [(today["nowcast"], report["current"][CURRENT]),
                        (direct, report["direct"][DIRECT])]:
        assert item["state"] == "predicted" and stats["ready"]
        assert item["train_n"] == stats["trainable"] == 97
        assert item["train_days"] == stats["train_days"] == 7

    # Retracting the only known label from day seven removes the optimistic date.
    event(db, issues[-1]+12*SLOT, six, None)
    delayed = grid_readiness.summarize(db, rows, cutoff)["direct"][DIRECT]
    assert delayed["missing_label"] == 1 and delayed["remaining_days"] == 1
    assert not delayed["ready"] and delayed["earliest_ready_utc_from_existing"] is None


@pytest.mark.parametrize("field,when", [
    ("issue_utc", DUE+NS), ("finished_utc", DUE), ("observed_utc", DUE),
    ("observed_utc", DUE-SLOT), ("received_utc", DUE-SLOT), ("target_start_utc", DUE),
])
def test_bad_timing_fails_closed(db, field, when):
    row = case()
    row[field] = when.isoformat()
    with pytest.raises(ValueError):
        grid_readiness.summarize(db, [row], DUE+SLOT)


def test_duplicate_issue_fails_closed(db):
    with pytest.raises(ValueError, match="duplicate"):
        grid_readiness.summarize(db, [case(), case()], DUE)
