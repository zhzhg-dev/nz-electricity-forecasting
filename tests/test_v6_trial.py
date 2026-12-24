"""No real-time requests and no change to the operator's calendar."""
from contextlib import closing
import json

import pandas as pd
import pytest

from src.ingestion.vintages import record
from src.runtime.state import writer
from src.v6 import trial

FIRST = pd.Timestamp("2026-12-15T09:30Z")
SLOT = trial.SLOT


def test_bounded_calendar_without_backfills():
    plan = trial.Plan(FIRST,"model","point")
    ref = [FIRST-trial.MARGIN]

    def wait(s):
        ref[0] += pd.Timedelta(seconds=s)
    issued = []
    for issue in trial.windows(plan,lambda:ref[0],wait,lambda:False):
        assert issue-trial.MARGIN <= ref[0] < issue
        issued.append(issue)
    assert ref[0] == plan.finish
    assert issued[-1] == plan.finish
    assert sum(d <= plan.last for d in issued) == 1440
    assert len(issued) == len(set(issued)) == 1440+349
    ref[0] = FIRST+72*SLOT
    after = trial.windows(plan,lambda:ref[0],wait,lambda:False)
    assert next(after) == FIRST+73*SLOT
    assert list(trial.windows(plan,lambda:ref[0],wait,lambda:True)) == []


def test_no_data_keeps_denominator_across_follow_up(tmp_path):
    plan = trial.initialise(tmp_path, FIRST-SLOT)
    assert plan.first == FIRST
    assert trial.load_plan(tmp_path) == plan
    db = tmp_path/"pilot.sqlite3"
    with closing(trial.service.open_pilot(db)) as conn:
        late = trial.service.observe(conn,lambda _: pytest.fail("retro fetch"),
                                    clock=lambda:FIRST, expected_issue=FIRST)
        assert late["status"] == "missed"
    report = trial.report(tmp_path,plan,plan.finish+30*SLOT)
    assert report["matured"] == report["delivery"]["no_attempt"] == 1440
    assert report["paired"] == report["delivery"]["eligible"] == 0
    assert report["phase"] == "finished" and report["release"] == "hold"
    assert trial.status(tmp_path)["writer_active"] is False
    with writer(db):
        assert trial.status(tmp_path)["writer_active"]
    with pytest.raises(FileExistsError):
        trial.initialise(tmp_path,FIRST)


def test_plan_not_silently_extended(tmp_path):
    trial.initialise(tmp_path, FIRST-SLOT)
    path = tmp_path/"plan.json"
    data = json.loads(path.read_bytes())
    data["planned"] = 2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="calendar"):
        trial.load_plan(tmp_path)


def test_full_lifecycle_resume_does_not_issue_during_label_collection(tmp_path,monkeypatch):
    stamp = [FIRST-SLOT]
    monkeypatch.setattr(trial.service,"now",lambda:stamp[0])
    calls = []

    def ingest(db, *, read_timeout, alternate=False, download=None):
        assert callable(download)
        assert not alternate
        assert 0 < read_timeout <= 45
        calls.append(stamp[0])
        idx = pd.date_range(end=stamp[0].floor(SLOT)-SLOT, periods=1345, freq=SLOT)
        return record(db, pd.Series(1500., index=idx), stamp[0], b"fixture","test")

    def fast_windows(plan,clock,wait,stop):
        for t in [FIRST, plan.last+SLOT]:
            stamp[0] = t-trial.MARGIN
            yield t

    monkeypatch.setattr(trial.collector,"ingest",ingest)
    monkeypatch.setattr(trial,"windows",fast_windows)
    trial.run(tmp_path, True)
    assert len(calls)==3
    report = trial.status(tmp_path)
    assert report["delivery"]["eligible"] == 1
    assert report["delivery"]["no_attempt"] == 1439
    with closing(trial.service.read_pilot(tmp_path/"pilot.sqlite3")) as db:
        assert db.execute("SELECT count(*) FROM outlook").fetchone()[0]==1
    monkeypatch.setattr(trial,"weight_version",lambda:"mismatch")
    with pytest.raises(ValueError,match="original model"):
        trial.run(tmp_path,False)
    assert len(calls)==3
