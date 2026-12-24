"""Synthetic comparison: the unit is a common issue, never a separately scored series."""
from contextlib import closing
import json
import sqlite3

import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, ZONE
from src.v6 import grid_evidence as audit, grid_model

T = pd.Timestamp("2026-12-25 23:00", tz=ZONE).tz_convert("UTC")
MINUTE = pd.Timedelta(minutes=1)
NS = pd.Timedelta(1, "ns")
LOCK = grid_model.LOCK


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE events(slot INTEGER, seen INTEGER, mw REAL)")
        yield db


def row(t=T, direct=1010., transfer=1005.):
    fit = dict(state="predicted", train_n=96, train_days=7, fit_sha256="private-fit",
               tail_slots=16)
    return dict(**fit, issue_utc=t.isoformat(), model_id="direct", version="g1",
                finished_utc=(t-MINUTE).isoformat(), observed_utc=(t-4*MINUTE).isoformat(),
                received_utc=(t-3*MINUTE).isoformat(), target_start_utc=(t+12*SLOT).isoformat(),
                gz1_mean_mw=200., gz1_delta_mw=4., gz2_mean_mw=800., gz2_delta_mw=0.,
                p50=1030., control_mw=1020., augmented_mw=direct,
                nowcast=dict(**fit, model_id="now", version="n1", prior_mw=1020.,
                             target_start_utc=(t-SLOT).isoformat(), control_mw=990.,
                             augmented_mw=980., control_6h_mw=1015., augmented_6h_mw=transfer))


def event(db, issue, value, offset=0*NS):
    db.execute("INSERT INTO events VALUES(?,?,?)",
               ((issue+12*SLOT).value, (issue+LOCK+offset).value, value))


def only(report):
    assert len(report["by_version"]) == 1
    return next(iter(report["by_version"].values()))


def test_only_exact_common_issues_and_frozen_labels_count(db):
    rows = [row(T+k*SLOT) for k in range(5)]
    del rows[1]["nowcast"]
    rows[2]["state"] = "warming_up"
    rows[3]["nowcast"]["state"] = "warming_up"
    for i in range(5):
        event(db, T+i*SLOT, 1000.)
    event(db, T, 9999., NS)
    event(db, T+4*SLOT, 1000., -NS)
    db.execute("UPDATE events SET mw=NULL WHERE seen=?", ((T+4*SLOT+LOCK).value,))
    db.execute("PRAGMA query_only=ON")
    result = audit.summarize(db, rows, T+LOCK-NS)
    assert result["common"] == 2 and result["excluded"] == {"no_current": 1, "warming_up": 2}
    assert only(result) == dict(pending=2, missing_label=0, paired=0, dates=0)
    assert result["trial_credit"] == 0 and result["release"] == "hold"
    assert only(audit.summarize(db, rows, T+LOCK))["paired"] == 1
    scored = audit.summarize(db, rows, T+LOCK+5*SLOT)
    group = only(scored)
    assert (group["paired"], group["pending"], group["missing_label"]) == (1, 0, 1)
    assert group["mae_mw"] == dict(original=30., direct_control=20., direct_sensor=10.,
                                    transfer_control=15., transfer_sensor=5.)
    assert "omit_date_min_mw" not in group["contrasts"]["direct_increment"]
    raw = json.dumps(scored, allow_nan=False)
    assert all(s not in raw for s in ("private-fit", "gz1", "observed_utc", "input_sha256"))


def test_adjacent_slots_do_not_count_as_distinct_dates_and_versions_never_pool(db):
    rows = [row(T), row(T+SLOT), row(T+2*SLOT, direct=1040.), row(T+3*SLOT)]
    rows[3]["nowcast"]["version"] = "n2"
    for i in range(4):
        event(db, T+i*SLOT, 1000.)
    scores = audit.summarize(db, rows, T+LOCK+4*SLOT)["by_version"]
    assert scores["direct:g1:now:n2"]["paired"] == 1
    first = scores["direct:g1:now:n1"]
    assert (first["paired"], first["dates"]) == (3, 2)
    # Two issues at 23:00 and 23:30 improve by 10. A single midnight case loses 20.
    diff = first["contrasts"]["direct_increment"]
    assert diff == dict(delta_mw=0., equal_date_delta_mw=5., lower_dates=1, higher_dates=1,
                        tied_dates=0, omit_date_min_mw=-10., omit_date_max_mw=20.)
    assert first["contrasts"]["transfer_increment"]["delta_mw"] == -10.
    assert first["contrasts"]["transfer_vs_direct"]["delta_mw"] == -15.


@pytest.mark.parametrize("field, value", [("train_n", 95), ("train_days", 6), ("fit_sha256", ""),
                                           ("control_mw", float("inf")), ("augmented_mw", -1.)])
def test_incomplete_pairs_never_render_as_valid(db, field, value):
    with pytest.raises(ValueError):
        audit.summarize(db, [dict(row(), **{field: value})], T+LOCK)
    with pytest.raises(ValueError):
        audit.summarize(db, [dict(row(), nowcast=dict(row()["nowcast"], tail_slots=15))], T+LOCK)


def test_no_future_or_failed_predictions(db):
    rows = [row(), row(T+SLOT), row(T+2*SLOT)]
    rows[0]["state"] = "fit_failed"
    rows[1] = dict(issue_utc=(T+SLOT).isoformat(), finished_utc=(T+SLOT-MINUTE).isoformat(),
                   state="source_failed")
    result = audit.summarize(db, rows, T+SLOT)
    assert result["excluded"] == {"direct_failed": 1, "source_failed": 1}
    assert result["recorded"] == 2 and result["common"] == 0 and not result["by_version"]
