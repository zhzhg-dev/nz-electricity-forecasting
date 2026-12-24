"""Synthetic in-memory ledgers only; do not read any private pilot files."""
from contextlib import closing
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, ZONE
from src.v6 import grid_model as grid

START = pd.Timestamp("2026-01-05 00:00", tz=ZONE).tz_convert("UTC")
CURRENT = START+pd.Timedelta(days=30)
CUTOFF = CURRENT-pd.Timedelta(minutes=3)


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE events(slot INTEGER, seen INTEGER, mw REAL, PRIMARY KEY(slot,seen))")
        yield conn


def event(db, issue, when, mw):
    db.execute("INSERT INTO events VALUES (?,?,?)", ((issue+12*SLOT).value, when.value, mw))


def sample(issue=CURRENT, sign=1):
    r = dict(issue_utc=issue.isoformat(), version="v1", tail_slots=17, p50=1200.,
             received_utc=(issue-pd.Timedelta(minutes=4)).isoformat(),
             observed_utc=(issue-pd.Timedelta(minutes=6)).isoformat(),
             gz1_mean_mw=200., gz1_delta_mw=4.*sign, gz2_mean_mw=800., gz2_delta_mw=0.)
    if issue != CURRENT:
        r["finished_utc"] = (issue-pd.Timedelta(minutes=3)).isoformat()
    return r


def cases(db, days=8, slots=12):
    rows = []
    for d in range(days):
        for j in range(slots):
            t = START+pd.Timedelta(days=d)+j*SLOT
            sign = (-1)**d
            rows.append(sample(t, sign))
            event(db, t, t+grid.LOCK, 1200.+50*sign)
    return rows


def test_emi_label_time_boundary_and_locked_null(db):
    lock = START+13*SLOT+pd.Timedelta(days=7)
    event(db, START, START+12*SLOT, 2000.)  # not a completed interval
    assert grid.label(db, START, lock) is None
    event(db, START, lock-SLOT, 1400.)
    event(db, START, lock, 1500.)
    event(db, START, lock+pd.Timedelta(1, "ns"), 1900.)
    assert grid.label(db, START, lock-pd.Timedelta(1, "ns")) is None
    assert grid.label(db, START, lock) == grid.label(db, START, lock+SLOT) == 1500.
    event(db, START+SLOT, lock, 900.)
    event(db, START+SLOT, lock+SLOT, None)
    assert grid.label(db, START+SLOT, lock+2*SLOT) is None


@pytest.mark.parametrize("days,slots,n,ready", [(8, 12, 95, False), (6, 16, 96, False),
                                              (7, 14, 96, True)])
def test_both_warmup_thresholds(db, days, slots, n, ready):
    rows = cases(db, days, slots)[:n]
    result = grid.fit_pair(db, rows, sample(), CUTOFF)
    assert result["train_days"] == days and result["train_n"] == n
    assert result["state"] == ("predicted" if ready else "warming_up")
    assert all((key in result) == ready for key in ("fit_sha256", "control_mw", "augmented_mw"))
    json.dumps(result, allow_nan=False)


def test_sensor_ablation_scale_and_provenance(db):
    prior = cases(db)
    result = grid.fit_pair(db, prior, sample(), CUTOFF)
    assert result["model_id"] == grid.MODEL_ID and len(result["fit_sha256"]) == 64
    # Balanced, orthogonal signal; 96/(96+24) shrinkage. Constant columns are safe.
    assert result["control_mw"] == pytest.approx(1200.)
    assert result["augmented_mw"] == pytest.approx(1240.)
    shifted = grid.fit_pair(db, prior[::-1], dict(sample(), gz1_delta_mw=-12.), CUTOFF)
    assert shifted["fit_sha256"] == result["fit_sha256"]
    assert shifted["control_mw"] == result["control_mw"]
    assert shifted["augmented_mw"] == pytest.approx(1080.)
    prior[0]["gz1_delta_mw"] += 10.
    changed = grid.fit_pair(db, prior, sample(), CUTOFF)
    assert changed["fit_sha256"] != result["fit_sha256"]
    assert changed["control_mw"] == result["control_mw"]


def test_only_mature_same_version_pairs_affect_fitting(db):
    rows = cases(db)
    reference = grid.fit_pair(db, rows, sample(), CUTOFF)
    event(db, START, START+grid.LOCK+SLOT, 9999.)
    future = CURRENT-grid.LOCK  # matures three minutes after this fit
    event(db, future, CUTOFF-SLOT, 9999.)
    event(db, future, future+grid.LOCK, 9999.)
    old = START-SLOT
    event(db, old, old+grid.LOCK, 9000.)
    extra = [sample(future), sample(CURRENT+SLOT), dict(sample(old), version="v0"), sample(old-SLOT)]
    assert grid.fit_pair(db, rows+extra, sample(), CUTOFF) == reference
    assert grid.fit_pair(db, rows, dict(sample(), version="v2"), CUTOFF)["train_n"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        grid.fit_pair(db, rows+[rows[0]], sample(), CUTOFF)


def test_current_and_historical_chronology(db):
    with pytest.raises(ValueError, match="timing"):
        grid.fit_pair(db, [], dict(sample(), observed_utc=(CURRENT-SLOT).isoformat()), CUTOFF)
    with pytest.raises(ValueError, match="timing"):
        grid.fit_pair(db, [], dict(sample(), received_utc=(CURRENT-pd.Timedelta(minutes=6)).isoformat()), CUTOFF)
    with pytest.raises(ValueError, match="timing"):
        grid.fit_pair(db, [], sample(), CURRENT)
    with pytest.raises(ValueError, match="timing"):
        grid.fit_pair(db, [], dict(sample(), observed_utc=CUTOFF.isoformat()), CUTOFF)
    with pytest.raises(ValueError, match="timing"):
        grid.fit_pair(db, [], sample(), CUTOFF-pd.Timedelta(minutes=2))
    with pytest.raises(ValueError, match="timing"):
        grid.fit_pair(db, [dict(sample(START), finished_utc=START.isoformat())], sample(), CUTOFF)
    with pytest.raises(ValueError, match="unaligned"):
        grid.label(db, CUTOFF, CURRENT)
    for bad in ({"gz2_mean_mw": np.nan}, {"p50": -1}, {"tail_slots": 37}):
        with pytest.raises(ValueError, match="invalid_grid"):
            grid.fit_pair(db, [], dict(sample(), **bad), CUTOFF)


def test_previous_algorithm_and_failed_direct_fit_cannot_supply_training_rows(db):
    rows = cases(db)
    rows[0].update(model_id="old")
    rows[1].update(state="fit_failed")
    assert grid.fit_pair(db, rows, sample(), CUTOFF)["train_n"] == 94
