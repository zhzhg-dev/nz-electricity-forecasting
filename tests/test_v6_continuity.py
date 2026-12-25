"""The optional bridge must not send a second EMI request or change a V6 score."""
from contextlib import closing
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.runtime.state import writer, WriterBusy
from src.v5 import service
from src.v6 import continuity as bridge, grid_signal, trial

SLOT = trial.SLOT


@pytest.fixture
def rig(tmp_path, monkeypatch):
    root = tmp_path/"trial"
    root.mkdir()
    plan = trial.initialise(root, pd.Timestamp("2026-12-15T09:00Z"))
    with closing(service.open_pilot(root/"pilot.sqlite3")):
        pass
    r = SimpleNamespace(plan=plan, root=root, path=bridge._folder(root)/bridge.FILE,
                        now=plan.last, grid=0, emi=0, pin=bridge._pin(root))
    r.clock = lambda: r.now
    r.status = lambda: bridge.status(root, r.now)

    def sensor(clock):
        r.grid += 1
        stamp = clock().isoformat()
        return dict(received_utc=stamp, observed_utc=stamp, source_sha256="fake",
                    gz1_mean_mw=200., gz2_mean_mw=900., gz1_delta_mw=2., gz2_delta_mw=-4.)

    def download(seconds, alternate, days):
        assert 0 < seconds <= 45 and not alternate and days == 32
        r.emi += 1
        return pd.Series([1150.], index=[r.now.floor(SLOT)-SLOT]), r.now, b"data", "fixture"

    def one(due, grid=False):
        r.now = due-trial.MARGIN
        monkeypatch.setattr(trial, "windows", lambda *_: iter([due]))
        bridge.run(root, r.pin, clock=r.clock, grid=grid)
        r.now = due

    r.one = one
    monkeypatch.setattr(bridge.transport, "_download", download)
    monkeypatch.setattr(bridge.transpower, "bounded_fetch", sensor)
    return r


def test_status_is_read_only_and_calendar_never_slides(rig):
    r = rig
    r.now = r.plan.first
    before = {p.name: p.read_bytes() for p in r.root.iterdir()}
    check = r.status()
    assert check["phase"] == "waiting" and not check["ledger_exists"]
    assert check["trial_credit"] == 0 and check["release"] == "hold"
    assert not r.path.parent.exists()
    with pytest.raises(ValueError, match="outside its fixed calendar"):
        bridge.run(r.root, r.pin, clock=r.clock)
    r.now = r.plan.last+bridge.DURATION*SLOT
    end = r.status()
    assert end["phase"] == "ended" and end["elapsed"] == 1440
    assert end["v6_emi"] == dict(due=349, received=0, missing=349)
    assert end["own_emi"]["due"] == 1091
    assert end["last_nz"] == check["last_nz"]
    with pytest.raises(ValueError):
        bridge.run(r.root, r.pin, clock=r.clock)
    assert before == {p.name: p.read_bytes() for p in r.root.iterdir()}
    assert (r.grid, r.emi) == (0, 0)


def test_original_owns_final_lock_and_only_in_window_receipts_count(rig):
    r = rig
    end = r.plan.finish
    with closing(service.open_pilot(r.root/"pilot.sqlite3")) as db, db:
        for t in [end-SLOT-trial.MARGIN, end-SLOT-pd.Timedelta(seconds=1),
                  end-trial.MARGIN-pd.Timedelta(seconds=1), end]:
            db.execute("INSERT INTO receipts(seen) VALUES(?)", (t.value,))
    original = (r.root/"pilot.sqlite3").read_bytes()
    r.one(r.plan.last+SLOT)
    r.one(end)
    assert r.status()["v6_emi"] == dict(due=349, received=1, missing=348)
    assert r.emi == r.grid == 0  # no fallback even on the missing final lock
    r.one(end+SLOT)
    r.one(end+SLOT)
    assert r.status()["own_emi"] == dict(due=1, attempted=1, received=1, failed=0, unfinished=0)
    assert r.emi == 1 and r.grid == 0
    assert original == (r.root/"pilot.sqlite3").read_bytes()
    with closing(service.read_pilot(r.path)) as db:
        assert db.execute("SELECT count(*) FROM receipts").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM issued_v1").fetchone() == (0,)


def test_grid_requires_two_opt_ins_and_respects_revocation(rig):
    r = rig
    first = r.plan.last+SLOT
    grid_signal.configure(r.root, r.plan, True, lambda: r.plan.last-SLOT)
    r.one(first)  # original enabled, bridge opt-in absent
    assert r.grid == 1  # activation check only
    r.one(first+SLOT, True)
    r.one(first+SLOT, True)
    assert r.grid == 2 and r.status()["grid"]["received"] == 1
    grid_signal.configure(r.root, r.plan, False, r.clock)
    r.one(first+2*SLOT, True)
    assert r.grid == 2 and r.emi == 0


def test_changed_plan_or_active_writer_or_stop_blocks_run(rig):
    r = rig
    with pytest.raises(ValueError, match="mismatch"):
        bridge.run(r.root, "wrong", clock=r.clock)
    with writer(r.path), pytest.raises(WriterBusy):
        r.one(r.plan.finish+SLOT)
    (r.path.parent/"STOP").touch()
    with pytest.raises(ValueError, match="paused"):
        r.one(r.plan.finish+SLOT)
    assert r.emi == 0


@pytest.mark.parametrize("failure", ["late", "error", "pause"])
def test_attempt_survives_failure_restart_and_late_answer(rig, monkeypatch, failure):
    r = rig
    due = r.plan.finish+SLOT
    original = bridge.transport._download

    def fail(*args):
        item = original(*args)
        if failure == "error":
            raise TimeoutError("sensitive connection details")
        if failure == "late":
            r.now = due
        if failure == "pause":
            (r.root/"STOP").touch()
        return item

    monkeypatch.setattr(bridge.transport, "_download", fail)
    r.one(due)
    if failure != "pause":
        r.one(due)
    summary = r.status()
    assert r.emi == 1 and summary["own_emi"]["received"] == 0
    assert summary["own_emi"]["failed" if failure == "error" else "unfinished"] == 1
    assert "sensitive" not in json.dumps(summary)


def test_crash_after_receipt_is_visible_without_rewriting_or_retrying(rig, monkeypatch):
    r = rig
    original = bridge.vintages.record

    def crash(*args):
        original(*args)
        raise KeyboardInterrupt()

    monkeypatch.setattr(bridge.vintages, "record", crash)
    with pytest.raises(KeyboardInterrupt):
        r.one(r.plan.finish+SLOT)
    r.one(r.plan.finish+SLOT)
    assert r.emi == 1 and r.status()["own_emi"]["received"] == 1
    with closing(service.read_pilot(r.path)) as db:
        assert db.execute("SELECT count(*) FROM results").fetchone()[0] == 0


def test_broken_optional_ledger_does_not_take_down_emi(rig):
    r = rig
    (r.root/grid_signal.FILE).write_bytes(b"broken")
    r.one(r.plan.finish+SLOT, True)
    assert (r.emi, r.grid) == (1, 0)
    assert r.status()["own_emi"]["received"] == 1


def test_late_wakeup_prioritises_emi(rig, monkeypatch):
    r = rig
    due = r.plan.finish+SLOT
    grid_signal.configure(r.root, r.plan, True, lambda: r.plan.last-SLOT)
    r.now = due-pd.Timedelta(seconds=30)
    original = bridge.transport._download

    def fetch(*args):
        assert r.grid == 1  # only activation so far
        item = original(*args)
        r.now += pd.Timedelta(seconds=14)
        return item

    monkeypatch.setattr(bridge.transport, "_download", fetch)
    monkeypatch.setattr(trial, "windows", lambda *_: iter([due]))
    bridge.run(r.root, r.pin, grid=True, clock=r.clock)
    assert r.emi == r.grid == 1
