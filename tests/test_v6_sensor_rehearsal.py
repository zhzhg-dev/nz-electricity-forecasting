"""Rehearse a whole sensor warm-up with synthetic loads, clocks and isolated ledgers."""
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from src.ingestion.vintages import record
from src.models.demand_v2 import SLOT, ZONE
from src.models.registry import HISTORY
from src.v5 import service
from src.v6 import gap_shadow, grid_signal, trial


START = pd.Timestamp("2026-12-24 00:00", tz=ZONE).tz_convert("UTC")
DAY = pd.Timedelta(days=1)
NS = pd.Timedelta(1, "ns")


def _sensor(clock):
    received = clock()
    k = int((received.ceil(SLOT)-START)/SLOT)
    return dict(observed_utc=received.floor("5min").isoformat(), received_utc=received.isoformat(),
                source_sha256="synthetic", gz1_mean_mw=180.+k%29, gz1_delta_mw=k%9-4.,
                gz2_mean_mw=1100.+80*np.sin(k*np.pi/24), gz2_delta_mw=k%17-8.)


def _rehearse(root, db):
    """Real capture paths. Only transport and the clock are synthetic."""
    plan = trial.Plan(START, "fixture", "fixture")
    grid_signal.configure(root, plan, True, lambda: START-SLOT)
    # Six NZ dates supply 96 rows. The first window of date seven must mature
    # separately for the closing target and the six-hour target.
    training = [START+d*DAY+j*SLOT for d in range(6) for j in range(16)]
    seventh = START+6*DAY
    lock = seventh+service.LABEL_AGE
    checks = (lock, lock+SLOT, seventh+gap_shadow.LOCK+SLOT)
    first_unseen = START-HISTORY*SLOT
    for issue in [*training, seventh, *checks]:
        cutoff = issue-pd.Timedelta(minutes=4)
        # 9 hours of missing history: only the shadow models may predict.
        end = issue-18*SLOT
        index = pd.date_range(first_unseen, end, freq=SLOT, inclusive="left")
        k = (index-START)/SLOT
        loads = pd.Series(1300.+90*np.sin(k*np.pi/24)+k%29, index=index)
        first_unseen = end

        def fetch(conn):
            return record(conn, loads, cutoff, cutoff.isoformat().encode(), "synthetic")

        clock = lambda: cutoff
        attempt = service.observe(db, fetch, clock, expected_issue=issue)
        assert attempt["status"] == "blocked" and attempt["reason"] == "stale_readings"
        assert gap_shadow.capture(root, db, plan, issue, clock) == "recorded"
        assert grid_signal.capture(root, db, plan, issue, clock) in ("warming_up", "predicted")
    assert not db.execute("SELECT 1 FROM outlook").fetchone()
    with closing(service.read_pilot(root/grid_signal.FILE)) as side:
        rows = grid_signal._history(side, checks[-1])
    assert len(rows) == 100  # activation probe is never a training case
    return rows[-3:]


def test_same_receipts_different_label_clocks_and_frozen_outcomes(tmp_path, monkeypatch):
    monkeypatch.setattr(grid_signal.transpower, "bounded_fetch", _sensor)
    with closing(service.open_pilot(tmp_path/"pilot.sqlite3")) as db:
        cold, current, both = _rehearse(tmp_path, db)
        for item in (cold, cold["nowcast"], current):
            assert (item["state"], item["train_n"], item["train_days"]) == ("warming_up", 96, 6)
            assert "augmented_mw" not in item
        for item in (current["nowcast"], both["nowcast"], both):
            assert (item["state"], item["train_n"], item["train_days"]) == ("predicted", 97, 7)
            assert np.isfinite([item["control_mw"], item["augmented_mw"]]).all()
        assert current["nowcast"]["fit_sha256"] == both["nowcast"]["fit_sha256"]
        assert both["fit_sha256"] != both["nowcast"]["fit_sha256"]

        # The propagated forecast of the earlier issue and the closing estimate
        # of the later issue refer to the same physical half-hour.
        earlier = pd.Timestamp(current["issue_utc"])
        later = pd.Timestamp(both["issue_utc"])
        assert earlier+12*SLOT == later-SLOT
        target = later+12*SLOT
        deadline = later+gap_shadow.LOCK
        shared = later+service.LABEL_AGE
        record(db, pd.Series([1200., 1350., 1450.], index=[earlier-SLOT, later-SLOT, target]),
               target+SLOT, b"initial", "synthetic")
        for when, value in ((deadline, 1410.), (deadline+NS, 9999.)):
            record(db, pd.Series([value], index=[target]), when, str(value).encode(), "synthetic")
        db.execute("PRAGMA query_only=ON")

        rows = [cold, current, both]

        def scores(stamp):
            report = grid_signal.now_score.summarize(db, rows, stamp)
            closing = next(iter(report["by_version"].values()))["corrected"]
            propagated = next(iter(report["by_gap_version"].values()))
            direct = grid_signal._metrics(db, rows, stamp)
            return closing, propagated, direct

        def counts(stamp):
            return [item["paired"] for item in scores(stamp)]

        assert counts(shared-NS) == [1, 0, 0]
        assert counts(shared) == [2, 1, 0]
        assert counts(deadline-NS) == [2, 1, 0]
        assert counts(deadline) == [2, 2, 1]
        report = grid_signal.status(tmp_path, db, trial.Plan(START, "fixture", "fixture"), deadline)
        audit = report["evidence"]
        assert audit["recorded"] == 100 and audit["common"] == 1
        assert audit["excluded"] == {"warming_up": 99}
        common = next(iter(audit["by_version"].values()))
        assert common["paired"] == common["dates"] == 1
        assert common["mae_mw"]["transfer_sensor"] == pytest.approx(
            abs(both["nowcast"]["augmented_6h_mw"]-1410.))
        assert common["mae_mw"]["direct_sensor"] == pytest.approx(abs(both["augmented_mw"]-1410.))
        frozen = scores(deadline)
        assert scores(deadline+DAY) == frozen
        _, propagated, direct = frozen
        for arm in ("control", "augmented"):
            assert direct[arm+"_mae_mw"] == pytest.approx(abs(both[arm+"_mw"]-1410.))
            expected = (abs(current["nowcast"][arm+"_6h_mw"]-1350.)
                        + abs(both["nowcast"][arm+"_6h_mw"]-1410.))/2
            assert propagated[arm+"_mae_mw"] == pytest.approx(expected)
