"""Simulate bounded EMI requests; no real network, pilot or wall-clock waits."""
from contextlib import closing
import json
from queue import SimpleQueue
from threading import Event
from types import SimpleNamespace

import pandas as pd
import pytest
from requests.exceptions import ReadTimeout

from src.ingestion.vintages import as_of, record
from src.models.demand_v2 import SLOT, ZONE
from src.v5 import collector, service
from src.v6 import transport, trial

DUE = pd.Timestamp("2026-12-24T11:00Z")  # Midnight NZ: request still belongs to the previous day.
FULL, SHORT = collector.FULL_DAYS, collector.RECOVERY_DAYS


def report(stamp, days=FULL):
    stop = stamp.tz_convert(ZONE).normalize()
    start = stop-pd.DateOffset(days=days)
    idx = pd.date_range(start.tz_convert("UTC"), stamp.floor(SLOT)-SLOT, freq=SLOT)
    url = (f"{collector.URL}?DateFrom={start:%Y%m%d}&DateTo={stop:%Y%m%d}"
           "&RegionType=ZONE&TimeScale=TP&Show=Gwh")
    return pd.Series(1500., index=idx), stamp, f"private{days}".encode(), url


@pytest.fixture
def rig(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=DUE-trial.MARGIN)
    monkeypatch.setattr(service, "now", lambda: clock.now)
    monkeypatch.setattr(trial.time, "sleep", lambda s: setattr(clock, "now", clock.now+pd.Timedelta(seconds=s)))
    def deny_http(*args, **kwargs):
        raise AssertionError("unexpected HTTP")

    monkeypatch.setattr(collector.requests, "get", deny_http)
    with closing(service.open_pilot(tmp_path/"pilot.sqlite3")) as db:
        clock.db, clock.root, clock.stop = db, tmp_path, tmp_path/"STOP"
        clock.run = lambda: trial.attempt_window(
            tmp_path, db, trial.Plan(DUE, "test", "test"), DUE, clock.stop.exists)
        yield clock


def test_recovery_query_keeps_same_report_units_and_nz_dates(rig, monkeypatch):
    requests = []

    def inspect(url, **kwargs):
        requests.append((url, kwargs["params"]))
        raise ReadTimeout()

    monkeypatch.setattr(collector, "now", lambda: rig.now)
    monkeypatch.setattr(collector.requests, "get", inspect)
    for days in FULL, SHORT:
        with pytest.raises(ReadTimeout):
            collector.fetch(days=days)
    with pytest.raises(ValueError):
        collector.fetch(days=1)
    (url, normal), (other, compact) = requests
    assert url == other == collector.URL
    assert normal["DateTo"] == "20261224"
    assert normal["DateFrom"] == "20261122"
    assert compact == dict(normal, DateFrom="20261215")


@pytest.mark.parametrize("seed", ["recent", "cold", "expired", "short_only", "fragmented", "stale"])
def test_last_attempt_is_short_only_with_usable_recent_full_history(rig, monkeypatch, seed):
    if seed != "cold":
        seen = rig.now-(pd.Timedelta(hours=13) if seed == "expired" else SLOT)
        series, _, raw, url = report(seen)
        if seed == "fragmented":
            series.iloc[-620:-610] = float("nan")
        if seed == "stale":
            series = series.loc[:DUE-21*SLOT]
        if seed == "short_only":
            url = report(seen, SHORT)[3]  # Rich history alone cannot qualify a short receipt.
        record(rig.db, series, seen, raw, url)

    calls = []

    def fetch(*, days, alternate, read_timeout):
        calls.append((days, alternate))
        if len(calls) < 3:
            raise ReadTimeout("private failure")
        data, stamp, raw, url = report(rig.now, days)
        if days == SHORT:
            data.iloc[-60] = float("nan")  # Explicit retraction, not a missing grid row.
        if seed == "stale":
            data = data.loc[:DUE-19*SLOT]
        return data, stamp, raw, url

    monkeypatch.setattr(collector, "fetch", fetch)
    rig.run()
    rig.run()
    final = SHORT if seed in ("recent", "stale") else FULL
    assert calls == [(FULL, False), (FULL, True), (final, False)]
    assert rig.db.execute("SELECT count(*) FROM attempts").fetchone() == (3,)
    output = rig.db.execute("SELECT issue FROM outlook").fetchall()
    if seed == "stale":
        assert not output
        assert rig.db.execute("SELECT state,reason FROM attempts ORDER BY id DESC LIMIT 1").fetchone() == (
            "blocked", "stale_readings")
        assert rig.db.execute("SELECT count(*) FROM receipts").fetchone() == (2,)
    else:
        assert output == [(DUE.value,)]
    if seed == "recent":
        history = as_of(rig.db, rig.now)
        assert pd.isna(history.iloc[-60]) and history.iloc[-1000] == 1500.
    log = (rig.root/"activity.jsonl").read_text()
    assert "private" not in log and "DateFrom" not in log
    attempts = [json.loads(line) for line in log.splitlines() if '"transport"' in line]
    assert attempts[-1]["transport"]["days"] == final


@pytest.mark.parametrize("damage", ["start", "hole", "truncated", "future", "blank"])
def test_bad_short_report_cannot_change_previous_history(rig, monkeypatch, damage):
    record(rig.db, *report(rig.now-SLOT))
    data, stamp, raw, url = report(rig.now, SHORT)
    if damage == "start":
        data = data.iloc[1:]
    elif damage == "hole":
        data = data.drop(data.index[23])
    elif damage == "truncated":
        data = data.iloc[:-5]
    elif damage == "future":
        data.loc[stamp.floor(SLOT)] = 1500.
    else:
        data[:] = float("nan")
    monkeypatch.setattr(collector, "fetch", lambda **kw: (data, stamp, raw, url))
    download = transport.receive(rig.db, DUE, 3, rig.stop.exists, {})
    with pytest.raises(ValueError):
        collector.ingest(rig.db, download=download)
    assert rig.db.execute("SELECT count(*) FROM receipts").fetchone() == (1,)


@pytest.mark.parametrize("interrupt", ["stop", "suspend", "early_receipt", "clock_rollback"])
def test_outside_deadline_and_pause_never_reach_record(rig, monkeypatch, interrupt):
    def fetch(**kwargs):
        seen = rig.now
        if interrupt == "stop":
            rig.stop.touch()
        elif interrupt == "suspend":
            rig.now = DUE
        elif interrupt == "early_receipt":
            seen -= SLOT
        else:
            rig.now -= SLOT
        return report(seen)

    monkeypatch.setattr(collector, "fetch", fetch)
    download = transport.receive(rig.db, DUE, 1, rig.stop.exists, {})
    with pytest.raises(ReadTimeout):
        collector.ingest(rig.db, download=download)
    assert service.receipt(rig.db) is None


def seed_outage(db, *, failures=3, reason="source:ReadTimeout"):
    for issue in (DUE-2*SLOT, DUE-SLOT):
        for n in range(failures):
            db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES (?,?,'failed',?)",
                       (issue.value, (issue-trial.MARGIN+pd.Timedelta(seconds=n+1)).value, reason))
    db.commit()


def test_sustained_timeout_spaces_retries_persists_limit_and_recovers(rig, monkeypatch):
    record(rig.db, *report(DUE-3*SLOT))
    seed_outage(rig.db)
    calls = []

    def fetch(**kwargs):
        calls.append((rig.now, kwargs["days"], kwargs["alternate"]))
        if len(calls) <= 2:
            raise ReadTimeout("private host")
        return report(rig.now)

    monkeypatch.setattr(collector, "fetch", fetch)
    start = rig.now
    rig.run()
    rig.run()  # resume in the same window: no third request
    assert calls == [(start, FULL, False), (start+pd.Timedelta(seconds=120), SHORT, True)]
    assert transport.reduced_retries(rig.db, DUE+SLOT)
    logs = (rig.root/"activity.jsonl").read_text().splitlines()
    assert len(logs) == 2 and all(json.loads(s)["transport"]["failure"] == "read" for s in logs)
    assert "private host" not in "".join(logs)
    rig.now = DUE+SLOT-trial.MARGIN
    trial.attempt_window(rig.root, rig.db, trial.Plan(DUE, "v", "p"), DUE+SLOT, rig.stop.exists)
    assert calls[-1] == (rig.now, FULL, False)
    assert not transport.reduced_retries(rig.db, DUE+2*SLOT)
    assert rig.db.execute("SELECT count(*) FROM outlook").fetchone() == (1,)


def test_recovery_probe_resets_pressure_without_issue_credit(rig):
    seed_outage(rig.db)
    assert transport.reduced_retries(rig.db, DUE)
    record(rig.db, *report(DUE-pd.Timedelta(minutes=10)))
    assert not transport.reduced_retries(rig.db, DUE)
    assert not rig.db.execute("SELECT 1 FROM outlook").fetchall()


@pytest.mark.parametrize("count,reason", [(1, "source:ReadTimeout"), (3, "source:TemporaryReportError"),
                                          (2, "inference:Timeout")])
def test_no_pressure_from_an_unconfirmed_network_incident(rig, count, reason):
    seed_outage(rig.db, failures=count, reason=reason)
    assert not transport.reduced_retries(rig.db, DUE)


def test_stalled_download_cannot_write_late_or_start_another_request(rig, monkeypatch):
    entered, release, returned = Event(), Event(), Event()
    calls = []

    class ShortWait(SimpleQueue):
        def get(self, *, timeout):
            assert 0 < timeout < trial.MARGIN.total_seconds()
            assert entered.wait(2)
            return super().get(timeout=.01)

        def put(self, value):
            super().put(value)
            returned.set()

    def fetch(**kwargs):
        calls.append(kwargs)
        entered.set()
        release.wait(3)
        return report(rig.now)

    monkeypatch.setattr(transport, "SimpleQueue", ShortWait)
    monkeypatch.setattr(collector, "fetch", fetch)
    try:
        rig.run()
        rig.run()
        assert transport.busy() and len(calls) == 1
        records = [json.loads(s)["transport"] for s in (rig.root/"activity.jsonl").read_text().splitlines()]
        assert [r["failure"] for r in records] == ["total", "busy", "busy"]
        assert 1 <= rig.db.execute("SELECT count(*) FROM attempts").fetchone()[0] <= 3
    finally:
        release.set()
        assert returned.wait(2)
    assert not transport.busy() and service.receipt(rig.db) is None
    assert not rig.db.execute("SELECT 1 FROM outlook").fetchall()
