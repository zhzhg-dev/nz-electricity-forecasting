"""Offline checks for paired +6 h points, label locks and date sensitivity."""
from contextlib import closing
import json
from pathlib import Path

import pandas as pd
import pytest

from src.models.demand_v2 import SLOT
from src.v5 import service
from src.v6 import point_audit, trial

# NZ issue 17:00 on 16 Dec; the third target, but not issue, crosses midnight.
FIRST = pd.Timestamp("2026-12-16T04:00Z")
PLAN = trial.Plan(FIRST, "v5", "nhits")


@pytest.fixture
def db():
    with closing(service.open_pilot(Path(":memory:"))) as handle:
        yield handle


def store(db, issue, *, status="ready", change=None, point=None):
    target = issue+12*SLOT
    row = dict(horizon_hours=6, target_start_utc=target.isoformat(),
               target_end_utc=(target+SLOT).isoformat(), p50=1010., seasonal_mw=1020., nhits_mw=1000.)
    row.update(point or {})
    item = dict(issue_utc=issue.isoformat(), point_version="nhits", version="v5", status=status,
                point_check="available", region="UNI", unit="MW", forecasts=[None]*12+[row])
    item.update(change or {})
    db.execute("INSERT INTO outlook VALUES(?,?,?,?,?)",
               (issue.value, issue.value-1, issue.value-2, status, json.dumps(item)))


def label(db, issue, mw=1000., offset=0):
    db.execute("INSERT INTO events VALUES(?,?,?)",
               ((issue+12*SLOT).value, (issue+trial.LOCK).value+offset, mw))


def test_nz_target_dates_and_comparison_weights(db):
    for i, mw in enumerate([1000., 1010., 1020.]):
        issue = FIRST+i*SLOT
        store(db, issue, point={"nhits_mw": mw}, status="delayed")
        label(db, issue)
    db.execute("PRAGMA query_only=ON")
    out = point_audit.summarize(db, PLAN, FIRST+2*SLOT+trial.LOCK)
    assert out["matured"] == out["eligible"] == out["paired"] == 3
    assert out["trial_credit"] == 0 and out["target_dates"] == 2
    assert out["mae_mw"] == dict(v5=10., nhits=10., seasonal=20.)
    delta = out["nhits_minus_v5"]
    assert delta["wins"] == delta["losses"] == delta["ties"] == 1
    assert delta["delta_mw"] == 0 and delta["equal_date_delta_mw"] == 2.5
    assert delta["omit_date_delta_mw"] == {"2026-12-16": 10., "2026-12-17": -5.}
    assert out["v5_minus_seasonal"]["delta_mw"] == -10.
    json.dumps(out, allow_nan=False)


def test_no_legacy_credits_or_replacing_retracted_labels(db):
    store(db, FIRST)
    label(db, FIRST)
    label(db, FIRST, 1., 1)
    store(db, FIRST+SLOT, status="review")
    store(db, FIRST+2*SLOT, change={"point_check": "unavailable"})
    store(db, FIRST+3*SLOT)
    label(db, FIRST+3*SLOT, offset=-1)
    label(db, FIRST+3*SLOT, None)
    label(db, FIRST+3*SLOT, offset=1)
    early = point_audit.summarize(db, PLAN, FIRST+trial.LOCK-pd.Timedelta("1ns"))
    assert not early["matured"] and "mae_mw" not in early
    out = point_audit.summarize(db, PLAN, PLAN.finish+SLOT)
    assert out["matured"] == trial.SLOTS and out["eligible"] == 3
    assert out["no_point"] == out["missing_label"] == out["paired"] == 1
    assert out["mae_mw"]["nhits"] == 0 and not out["nhits_minus_v5"]["omit_date_delta_mw"]


@pytest.mark.parametrize(("change", "point"), [
    ({"version": "other"}, {}), ({"point_version": "other"}, {}),
    ({"issue_utc": (FIRST+SLOT).isoformat()}, {}), ({"region": "CNI"}, {}),
    ({}, {"target_start_utc": FIRST.isoformat()}), ({}, {"horizon_hours": 1}),
    ({}, {"nhits_mw": float("inf")}), ({}, {"p50": -1.}),
])
def test_mismatched_or_invalid_points_never_pool(db, change, point):
    store(db, FIRST, change=change, point=point)
    label(db, FIRST)
    with pytest.raises(ValueError):
        point_audit.summarize(db, PLAN, FIRST+trial.LOCK)
