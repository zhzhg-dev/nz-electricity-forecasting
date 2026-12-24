"""Synthetic delayed observations only; no HTTP, public writes or real trial."""
from contextlib import closing
import sqlite3

import pandas as pd
import pytest

from src.ingestion.vintages import record
from src.v6 import gap_shadow as side, trial

SLOT = trial.SLOT
FIRST = pd.Timestamp("2026-12-15T09:30Z")


@pytest.fixture
def rig(tmp_path, monkeypatch):
    plan = trial.initialise(tmp_path, FIRST-SLOT)
    stamp = FIRST-trial.MARGIN
    monkeypatch.setattr(trial.service, "now", lambda: stamp)
    with closing(trial.service.open_pilot(tmp_path/"pilot.sqlite3")) as db:
        def one(d=18):
            def ingest(conn, **kwargs):
                idx = pd.date_range(end=FIRST-(d+1)*SLOT, periods=1345, freq=SLOT)
                return record(conn, pd.Series(1500., index=idx), stamp, b"fixture", "test")
            monkeypatch.setattr(trial.collector, "ingest", ingest)
            trial.attempt_window(tmp_path, db, plan, FIRST, lambda: False)
        yield tmp_path, db, plan, one


@pytest.mark.parametrize("delay,primary,total", [(7, "delayed", 0), (9, "review", 1),
                                                 (18, "blocked", 1), (37, "blocked", 0)])
def test_isolated_estimates_and_deduplication(rig, delay, primary, total):
    root, db, plan, one = rig
    one(delay)
    one(delay)
    assert db.execute("SELECT state FROM attempts").fetchall() == [(primary,)]
    assert db.execute("SELECT count(*) FROM outlook").fetchone()[0] == int(delay <= 12)
    report = trial.report(root, plan, FIRST)
    assert report["delivery"]["eligible"] == int(delay == 7)
    assert report["long_gap"]["total"] == total
    if total:
        assert side.capture(root, db, plan, FIRST, trial.service.now) == "duplicate"
        with closing(sqlite3.connect(root/side.FILE)) as con:
            with pytest.raises(sqlite3.IntegrityError, match="Immutable"):
                con.execute("DELETE FROM estimates")
        assert report["long_gap"]["latest"]["tail_slots"] == delay
        assert side.status(root, db, plan, FIRST-SLOT)["total"] == 0
    else:
        assert not (root/side.FILE).exists()


def test_frozen_vintage_label_lock_and_no_replay_credit(rig, monkeypatch):
    root, db, plan, one = rig
    one()
    raw = side.status(root, db, plan, FIRST)["latest"]
    deadline = FIRST+trial.LOCK
    target = FIRST+12*SLOT
    for seen, value in [(deadline, 1510.), (deadline+SLOT, 2000.)]:
        record(db, pd.Series([value], index=[target]), seen, str(value).encode(), "test")
    assert side.summarize(db, [raw], deadline-SLOT)["by_version"][raw["version"]]["paired"] == 0
    monkeypatch.setattr(trial.service, "now", lambda: deadline+SLOT)
    stats = side.replay(root)
    assert stats["mode"] == "offline_replay_not_issued"
    assert stats["by_version"][raw["version"]]["seasonal_mae_mw"] == 10.
    status = trial.report(root, plan, deadline+SLOT)
    assert status["paired"] == 0 and status["long_gap"]["total"] == 1
    assert status["long_gap"]["by_version"] == stats["by_version"]


def test_shadow_failure_cannot_repeat_primary_or_write_late(rig, monkeypatch):
    root, db, plan, one = rig
    with monkeypatch.context() as patch:
        def broken(*args):
            raise ValueError("model unavailable")
        patch.setattr(side, "capture", broken)
        one()
    assert "shadow_failed" in (root/"activity.jsonl").read_text()
    assert db.execute("SELECT state FROM attempts").fetchall() == [("blocked",)]
    times = iter([FIRST-trial.MARGIN, FIRST])
    assert side.capture(root, db, plan, FIRST, lambda: next(times)) == "missed"
    assert side.status(root, db, plan, FIRST)["total"] == 0
    (root/"STOP").touch()
    assert side.capture(root, db, plan, FIRST, trial.service.now) == "skipped"


def test_sidecar_cannot_mix_trials(rig):
    root, db, plan, one = rig
    one()
    other = trial.Plan(plan.first, "another-model", plan.point_version)
    with pytest.raises(ValueError, match="wrong_shadow_plan"):
        side.capture(root, db, other, FIRST, trial.service.now)
    assert side.status(root, db, plan, FIRST)["total"] == 1


def test_missing_all_weekly_anchors_means_no_estimate():
    n = side.gap.HISTORY
    loads = pd.Series(1500., index=pd.date_range(end=FIRST-SLOT, periods=n, freq=SLOT))
    loads.iloc[-18:] = float("nan")
    for week in range(1, 5):
        loads.iloc[n+side.gap.LEAD-336*week] = float("nan")
    assert side.gap.estimate(loads, FIRST-trial.MARGIN) is None
