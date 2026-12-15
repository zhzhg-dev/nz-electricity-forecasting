"""Free-first runtime contract. No external requests or real observations."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.config import PATHS
from src.runtime.__main__ import main
from src.runtime import checks, state
from src.v5 import collector, service


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path/"private trial"/"pilot.sqlite3"
    monkeypatch.setattr(service, "DATABASE", path)
    monkeypatch.setattr(collector, "DATABASE", path)
    return path


def test_path_contract(tmp_path, monkeypatch):
    monkeypatch.delenv("NZ_PILOT_DIR", raising=False)
    assert state.database() == PATHS.interim/"observations"/"pilot.sqlite3"
    for name in ("", "relative"):
        monkeypatch.setenv("NZ_PILOT_DIR", name)
        with pytest.raises(ValueError, match="absolute"):
            state.database()
    monkeypatch.setenv("NZ_PILOT_DIR", str(tmp_path))
    assert state.database() == tmp_path/"pilot.sqlite3"


def test_fresh_checkout_offline_smoke(ledger,capsys):
    assert main(["doctor"]) == 0
    check = json.loads(capsys.readouterr().out)
    assert check["models"] == "ok" and check["ledger"] == "not_started"
    assert main(["rehearse","--demo"]) == 0
    assert json.loads(capsys.readouterr().out)["result"] == "matched"
    with TestClient(app) as client:
        assert client.get("/v3/availability").json()["state"] == "not_started"
        assert client.get("/v3/availability?days=0").status_code == 422
    assert not ledger.parent.exists()


def test_cli_transfer_and_private_api(ledger, tmp_path, monkeypatch, capsys):
    ledger.parent.mkdir()
    checks._fixture(ledger)
    monkeypatch.setattr(service, "now", lambda: pd.Timestamp("2026-08-01T12:01Z"))
    assert main(["audit"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["eligible"] == 1
    archive = str(tmp_path/"trial.pilot.zip")
    assert main(["rehearse"]) == main(["backup", archive]) == main(["verify", archive]) == 0
    assert main(["backup", archive]) == main(["restore", archive]) == 1
    assert main(["backup", str(tmp_path/"public.zip")]) == 1
    copy = tmp_path/"new host"/"pilot.sqlite3"
    monkeypatch.setattr(service, "DATABASE", copy)
    assert main(["restore", archive]) == 0
    with TestClient(app) as client:
        assert client.get("/v3/availability").json() == report
        assert client.get("/v3/readiness").json()["release"] == "hold"
        assert len(client.get("/v3/latest").json()["forecasts"]) == 49


def test_second_writer_stops_before_fetch(ledger):
    with state.writer(ledger):
        with pytest.raises(RuntimeError,match="already running"):
            collector.collect()
        assert not ledger.exists()
    with state.writer(ledger):
        pass


def test_one_week_foreground_loop_and_suspend(ledger, monkeypatch):
    clock = [pd.Timestamp("2026-09-25T15:02Z")]
    runs = []

    def sleep(seconds):
        # Simulate a suspend across two deadlines, then ordinary elapsed time.
        extra = 3600 if not runs and clock[0].minute == 2 else 0
        clock[0] += pd.Timedelta(seconds=seconds+extra)

    def observe(db, ingest):
        runs.append(clock[0])
        return {"status":"test"}

    monkeypatch.setattr(collector, "now", lambda: clock[0])
    monkeypatch.setattr(collector.time, "sleep", sleep)
    monkeypatch.setattr(collector,"observe",observe)
    assert main(["run","--days","0"]) == 1
    assert not ledger.exists()
    assert main(["run","--days","7"]) == 0
    assert len(runs) == len(set(runs)) == 334
    assert {t.minute for t in runs} == {25,55}
    assert runs[0] == pd.Timestamp("2026-09-25T16:25Z")
    assert clock[0] == pd.Timestamp("2026-10-02T15:00Z")
