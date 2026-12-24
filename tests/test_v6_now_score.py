"""Synthetic outcomes and private-sidecar shapes; no real files or network."""
from contextlib import closing
import json
import sqlite3

import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, ZONE
from src.v6 import now_score as score

DUE = pd.Timestamp("2026-12-25 00:00", tz=ZONE).tz_convert("UTC")
WEEK = pd.Timedelta(days=7)
NS = pd.Timedelta(1, "ns")


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE events(slot INTEGER, seen INTEGER, mw REAL, PRIMARY KEY(slot,seen))")
        yield conn


def event(db, target, seen, mw):
    db.execute("INSERT INTO events VALUES (?,?,?)", (target.value, seen.value, mw))


def case(t=DUE, *, version="v1", model="now", gap=None, cold=False):
    row = dict(issue_utc=t.isoformat(), finished_utc=(t-pd.Timedelta(minutes=2)).isoformat())
    item = dict(model_id=model, version=version, state="warming_up" if cold else "predicted",
                prior_mw=1200., seasonal_mw=1150.)
    if not cold:
        item.update(control_mw=1210., augmented_mw=1220.)
    if gap:
        row.update(version=gap, p50=1300.)
        if not cold:
            item.update(control_6h_mw=1310., augmented_6h_mw=1320.)
    return dict(**row, nowcast=item)


def test_current_slot_label_has_own_exact_cutoff_and_retractions(db):
    target, lock = DUE-SLOT, DUE+WEEK
    event(db, target, DUE-NS, 100.)  # not yet complete
    event(db, DUE, DUE+SLOT, 900.)  # next half-hour
    assert score.label(db, DUE, lock) is None
    event(db, target, DUE, 1200.)
    assert score.label(db, DUE, lock) == 1200.
    event(db, target, lock, 1210.)
    event(db, target, lock+NS, 9999.)
    assert score.label(db, DUE, lock-NS) is None
    assert score.label(db, DUE, lock) == score.label(db, DUE, lock+SLOT) == 1210.
    event(db, DUE, lock+SLOT, None)
    assert score.label(db, DUE+SLOT, lock+SLOT) is None
    with pytest.raises(ValueError, match="unaligned"):
        score.label(db, DUE+NS, lock)
    event(db, DUE+SLOT, DUE+2*SLOT, -1.)
    with pytest.raises(ValueError, match="invalid_nowcast_label"):
        score.label(db, DUE+2*SLOT, lock+2*SLOT)


def test_cold_start_does_not_dilute_corrected_sample_and_dates_are_local(db):
    rows = [case(DUE-SLOT, cold=True), case(), case(DUE+SLOT), case(DUE+2*SLOT)]
    event(db, DUE-2*SLOT, DUE, 1100.)
    event(db, DUE-SLOT, DUE, 1220.)
    event(db, DUE, DUE+SLOT, 1230.)
    db.execute("PRAGMA query_only=ON")
    out = score.summarize(db, rows, DUE+WEEK+2*SLOT)
    json.dumps(out, allow_nan=False)
    group = out["by_version"]["now:v1"]
    assert group["baseline"] == dict(eligible=4, mature=4, paired=3, dates=2, prior_mae_mw=50.,
                                     seasonal_mae_mw=pytest.approx(200/3))
    assert group["corrected"] == dict(eligible=3, mature=3, paired=2, dates=1, prior_mae_mw=25.,
                                      seasonal_mae_mw=75., control_mae_mw=15.,
                                      augmented_mae_mw=5., paired_delta_mw=-10.)
    assert out["by_gap_version"] == {}


def test_six_hour_pair_lock_is_independent_of_current_pair(db):
    rows = [case(gap="gap"), case(DUE+SLOT, gap="gap", cold=True)]
    end = DUE+13*SLOT+WEEK
    event(db, DUE+12*SLOT, end, 1300.)
    event(db, DUE+12*SLOT, end+NS, 800.)
    before = score.summarize(db, rows, end-NS)
    assert before["by_gap_version"]["now:v1:gap"] == dict(eligible=1, mature=0, paired=0, dates=0)
    result = score.summarize(db, rows, end+SLOT)
    assert result["by_version"]["now:v1"]["corrected"] == dict(eligible=1, mature=1, paired=0, dates=0)
    assert result["by_gap_version"]["now:v1:gap"] == dict(
        eligible=1, mature=1, paired=1, dates=1, long_gap_mae_mw=0., control_mae_mw=10.,
        augmented_mae_mw=20., paired_delta_mw=10.)


def test_versions_are_not_pooled_and_old_rows_remain_unscored(db):
    legacy = case(DUE-2*SLOT)
    del legacy["nowcast"]
    failed = dict(case(DUE-SLOT), nowcast={"state": "unavailable"})
    rows = [legacy, failed, case(gap="a"), case(DUE+SLOT, gap="b"),
            case(DUE+2*SLOT, version="v2", gap="a"), case(DUE+3*SLOT, model="other", gap="a"),
            case(DUE+4*SLOT, version="future")]
    result = score.summarize(db, rows, DUE+3*SLOT)
    assert result["mode"] == "shadow_only"
    assert result["absent"] == result["unavailable"] == 1
    assert set(result["by_gap_version"]) == {"now:v1:a", "now:v1:b", "now:v2:a", "other:v1:a"}
    assert set(result["by_version"]) == {"now:v1", "now:v2", "other:v1"}
    assert result["by_version"]["now:v1"]["corrected"]["eligible"] == 2
    with pytest.raises(ValueError, match="invalid_nowcast_record"):
        score.summarize(db, [dict(case(), finished_utc=DUE.isoformat())], DUE)
