"""Recovery drills with an isolated ledger, a simulated clock and no real HTTP."""
from contextlib import closing
import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from requests.exceptions import ReadTimeout

from src.ingestion.vintages import record
from src.runtime.state import writer
from src.v6 import trial, watchdog


@pytest.fixture
def rig(tmp_path, monkeypatch):
    plan = trial.initialise(tmp_path, pd.Timestamp("2026-12-15T09:00Z"))
    clock = SimpleNamespace(now=plan.first-trial.MARGIN)

    def advance(seconds):
        clock.now += pd.Timedelta(seconds=seconds)

    monkeypatch.setattr(trial.service, "now", lambda: clock.now)
    monkeypatch.setattr(trial.time, "sleep", advance)
    with closing(trial.service.open_pilot(tmp_path/"pilot.sqlite3")) as db:
        def attempt(due=plan.first):
            trial.attempt_window(tmp_path, db, plan, due, (tmp_path/"STOP").exists)
        yield SimpleNamespace(plan=plan, db=db, root=tmp_path, clock=clock, attempt=attempt)


def test_retry_across_restart_same_issue_one_delivery(rig, monkeypatch):
    calls = []

    def fetch(db, *, read_timeout, alternate, download):
        assert callable(download)
        assert alternate == (len(calls) == 1)
        assert read_timeout == 45
        calls.append(rig.clock.now)
        if len(calls) <= 2:
            if len(calls) == 1:
                (rig.root/"STOP").touch()
            raise ReadTimeout("do not persist exception contents")
        index = pd.date_range(end=rig.clock.now.floor(trial.SLOT)-trial.SLOT,
                              periods=1345, freq=trial.SLOT)
        return record(db, pd.Series(1500., index=index), rig.clock.now, b"test", "test")

    monkeypatch.setattr(trial.collector, "ingest", fetch)
    rig.attempt()
    assert len(calls) == 1
    trial.run(rig.root, False, arm=True)
    rig.attempt()
    rig.attempt()
    assert [(stamp-calls[0]).total_seconds() for stamp in calls] == [0, 15, 60]
    assert rig.db.execute("SELECT count(*) FROM attempts").fetchone() == (3,)
    assert rig.db.execute("SELECT issue FROM outlook").fetchall() == [(rig.plan.first.value,)]
    stats = trial.report(rig.root, rig.plan, rig.plan.first)["delivery"]
    assert stats["attempted"] == stats["eligible"] == 1
    assert "exception contents" not in (rig.root/"activity.jsonl").read_text()


@pytest.mark.parametrize("error,seconds,expected", [
    (ValueError, 300, 1), (ReadTimeout, 300, 3), (ReadTimeout, 14, 1), (ReadTimeout, 0, 0),
])
def test_only_network_retries_and_no_backfill(rig, monkeypatch, error, seconds, expected):
    rig.clock.now = rig.plan.first-pd.Timedelta(seconds=seconds)

    def fail(db, **kwargs):
        raise error()

    monkeypatch.setattr(trial.collector, "ingest", fail)
    rig.attempt()
    rig.attempt()
    assert rig.db.execute("SELECT count(*) FROM attempts").fetchone()[0] == expected
    assert not rig.db.execute("SELECT 1 FROM outlook").fetchall()


def test_guard_cannot_override_pause_concurrent_writer_expiry_or_mismatch(rig, monkeypatch):
    monkeypatch.setattr(trial, "collect", lambda *a: pytest.fail("Unexpected collection"))
    with writer(rig.root/"pilot.sqlite3"):
        trial.supervise(rig.root)
    stop = rig.root/"STOP"
    stop.touch()
    trial.supervise(rig.root)
    assert stop.is_file()
    rig.clock.now = rig.plan.finish
    with pytest.raises(ValueError, match="ended"):
        trial.run(rig.root, False, arm=True)
    assert stop.is_file()
    stop.unlink()
    trial.supervise(rig.root)
    rig.clock.now = rig.plan.first
    monkeypatch.setattr(trial, "weight_version", lambda: "different")
    with pytest.raises(ValueError, match="original model"):
        trial.supervise(rig.root)
    event = json.loads((rig.root/"activity.jsonl").read_text())
    assert event["event"] == "worker_failed"


def test_no_initialisation_of_missing_or_truncated_ledger(tmp_path, monkeypatch):
    trial.initialise(tmp_path, pd.Timestamp.now(tz="UTC")-trial.SLOT)
    monkeypatch.setattr(trial, "collect", lambda *a: pytest.fail("Unexpected collection"))
    with pytest.raises(FileNotFoundError):
        trial.supervise(tmp_path)
    ledger = tmp_path/"pilot.sqlite3"
    assert not ledger.exists()
    ledger.touch()
    with pytest.raises(ValueError, match="compatible"):
        trial.supervise(tmp_path)
    assert ledger.stat().st_size == 0


def test_login_guard_restarts_failed_child_then_honours_stop(tmp_path, monkeypatch):
    trial.initialise(tmp_path, pd.Timestamp.now(tz="UTC")-trial.SLOT)
    trial.service.open_pilot(tmp_path/"pilot.sqlite3").close()
    fingerprint = hashlib.sha256((tmp_path/"plan.json").read_bytes()).hexdigest()
    calls, waits = [], []

    def worker(command, check):
        assert command[1:] == ["-m", "src.v6.trial", "supervise", "--root", str(tmp_path)]
        assert not check
        assert trial.status(tmp_path)["watchdog_active"]
        calls.append(command)
        if len(calls) == 2:
            (tmp_path/"STOP").touch()
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(watchdog.subprocess, "run", worker)
    monkeypatch.setattr(watchdog.time, "sleep", waits.append)
    watchdog.watch(tmp_path, "wrong-plan")
    assert not calls
    watchdog.watch(tmp_path, fingerprint)
    watchdog.watch(tmp_path, fingerprint)
    assert len(calls) == 2 and sum(waits) == 120
    assert not trial.status(tmp_path)["watchdog_active"]


@pytest.mark.parametrize("guarded", [True, False])
def test_stuck_sensor_recycles_only_with_live_guard_after_recording(rig, monkeypatch, guarded):
    from threading import Event

    due = rig.plan.first
    tp = trial.transpower
    release, calls = Event(), []

    def sensor(clock):
        calls.append(clock())
        if len(calls) == 1:
            return {"probe": True}
        release.wait(timeout=5)
        return {"ignored": True}

    def ingest(db, **kwargs):
        idx = pd.date_range(end=due-2*trial.SLOT, periods=1345, freq=trial.SLOT)
        return record(db, pd.Series(1500., index=idx), rig.clock.now, b"emi", "test")

    def collect():
        trial.collect(rig.root, rig.db, rig.plan, probe=False)

    monkeypatch.setattr(tp, "fetch", sensor)
    monkeypatch.setattr(trial.collector, "ingest", ingest)
    monkeypatch.setattr(trial, "windows", lambda *args: iter([due]))
    trial.grid_signal.configure(rig.root, rig.plan, True, trial.service.now)
    monkeypatch.setattr(tp, "WAIT_SECONDS", .05)
    try:
        guard = rig.root/"watchdog.sqlite3"
        if guarded:
            with writer(guard), pytest.raises(TimeoutError, match="Grid worker"):
                collect()
        else:
            # A stale guard file does not promise a restart.
            with writer(guard):
                pass
            collect()
        assert tp.busy()
        events = [json.loads(line)["event"] for line in (rig.root/"activity.jsonl").read_text().splitlines()]
        assert events[-2:] == ["grid_signal", "grid_download_stalled" if guarded else "finished"]
        grid = trial.grid_signal.status(rig.root, rig.db, rig.plan, due)
        assert grid["windows"] == grid["failed"] == 1
        assert grid["latest"]["error"] == "TimeoutError"
    finally:
        release.set()
        assert tp._BUSY.acquire(timeout=2)
        tp._BUSY.release()
    # The watchdog can restart before the same issue boundary. No duplicate I/O.
    collect()
    assert len(calls) == 2  # activation probe and one scheduled sensor fetch
    assert rig.db.execute("SELECT issue FROM outlook").fetchall() == [(due.value,)]
    assert rig.db.execute("SELECT issue FROM attempts").fetchall() == [(due.value,)]


def test_suspend_during_backoff_past_boundary(rig, monkeypatch):
    def fail(db, **kwargs):
        raise ReadTimeout()

    def suspend(seconds):
        rig.clock.now += trial.SLOT

    monkeypatch.setattr(trial.collector, "ingest", fail)
    monkeypatch.setattr(trial.time, "sleep", suspend)
    rig.attempt()
    assert rig.db.execute("SELECT issue FROM attempts").fetchall() == [(rig.plan.first.value,)]
    assert not rig.db.execute("SELECT 1 FROM outlook").fetchall()


def test_blocked_and_follow_up_slots_are_not_replayed(rig, monkeypatch):
    def ingest(db, **kwargs):
        idx = pd.date_range(end=rig.clock.now.floor(trial.SLOT)-20*trial.SLOT,
                            periods=1345, freq=trial.SLOT)
        return record(db, pd.Series(1500., index=idx), rig.clock.now, b"test", "test")

    monkeypatch.setattr(trial.collector, "ingest", ingest)
    rig.attempt()
    rig.attempt()
    assert rig.db.execute("SELECT state FROM attempts").fetchall() == [("blocked",)]
    rig.clock.now = rig.plan.finish-trial.MARGIN
    rig.attempt(rig.plan.finish)
    rig.attempt(rig.plan.finish)
    assert rig.db.execute("SELECT count(*) FROM receipts").fetchone() == (2,)
    assert not rig.db.execute("SELECT 1 FROM outlook").fetchall()


def test_same_report_and_grid_for_both_official_routes(monkeypatch):
    requests = []

    class Reply:
        headers = {"content-type": "text/csv"}
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            if self.status_code >= 400:
                raise trial.collector.requests.HTTPError()

        def iter_content(self, size):
            yield ("Period start,Region ID,Demand (GWh)\n"
                   "15/12/2026 01:00:00,UNI,0.75\n"
                   f"15/12/2026 {next_start}:00,UNI,0.76\n").encode()

    def get(url, **kwargs):
        requests.append((url, kwargs["params"]))
        reply = Reply()
        reply.url = url
        return reply

    monkeypatch.setattr(trial.collector.requests, "get", get)
    monkeypatch.setattr(trial.collector, "now", lambda: pd.Timestamp("2026-12-16T03:00Z"))
    next_start = "01:30"
    for alternate in [False, True]:
        series, *_ = trial.collector.fetch(alternate=alternate)
        assert series.tolist() == [1500., 1520.]
    assert requests[0][0].replace("/Wholesale/", "/All/") == requests[1][0]
    assert requests[0][1] == requests[1][1]
    next_start = "02:00"
    with pytest.raises(ValueError, match="invalid_EMI_series"):
        trial.collector.fetch(alternate=True)
    Reply.status_code = 503
    with pytest.raises(trial.collector.TemporaryReportError):
        trial.collector.fetch()
    Reply.headers["Retry-After"] = "600"
    with pytest.raises(trial.collector.requests.HTTPError) as failure:
        trial.collector.fetch()
    assert type(failure.value).__name__ not in trial.TRANSIENT
