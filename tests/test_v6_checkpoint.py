"""Recovery points never stop or restart the trial. Synthetic ledgers only."""
from contextlib import closing
import json
import sqlite3

import pandas as pd
import pytest

from src.runtime.state import writer
from src.v5 import service
from src.v6 import checkpoint, handoff, trial

DUE = pd.Timestamp("2026-12-26T12:00Z")
STAMP = DUE+pd.Timedelta(minutes=9)


@pytest.fixture
def root(tmp_path, monkeypatch):
    source = tmp_path/"source"
    source.mkdir()
    plan = trial.initialise(source, DUE-trial.SLOT)
    monkeypatch.setattr(service, "now", lambda: STAMP)
    trial.emit(source, "started", **plan.fields())
    with closing(service.open_pilot(source/"pilot.sqlite3")) as db:
        with db:
            db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES(?,?,'failed','fixture')",
                       (DUE.value, (DUE-trial.MARGIN).value))
    return source


def create(source, dest):
    return checkpoint.create(source, dest, clock=lambda: STAMP)


def test_live_copy_drill_restore_preserve_source_and_existing_destination(root, tmp_path):
    dest = tmp_path/"safety"
    target = tmp_path/"recovered"
    with writer(root/"pilot.sqlite3"), writer(root/"watchdog.sqlite3"):
        original = handoff._describe(root)
        report = create(root, dest)
        pin = report["manifest_sha256"]
        assert report["counts"]["attempts"] == 1
        assert handoff.verify(dest, pin)["files"].keys() == handoff.REQUIRED
        drill = checkpoint.recover(dest, pin)
        assert drill["mode"] == "drill" and drill["counts"] == report["counts"]
        assert not drill["started_collector"]
        assert {p.name for p in tmp_path.iterdir()} == {"source", "safety"}
        installed = checkpoint.recover(dest, pin, destination=target)
        assert installed["mode"] == "restored_paused"
        assert installed["counts"] == report["counts"]
        assert handoff.verify(target, pin) == handoff.verify(dest, pin)
        assert (target/"STOP").is_file() and (dest/"STOP").is_file()
        assert not (root/"STOP").exists()
        assert original == handoff._describe(root)
        with pytest.raises(FileExistsError):
            checkpoint.recover(dest, pin, destination=target)
        with pytest.raises(FileExistsError):
            create(root, dest)
        assert handoff.verify(target, pin)


@pytest.mark.parametrize("change", ["activity", "commit", "new_sidecar", "stop"])
def test_mixed_cut_is_not_published(root, tmp_path, change, monkeypatch):
    dest = tmp_path/"safety"
    original = handoff._snapshot
    with closing(sqlite3.connect(root/"pilot.sqlite3")) as other:
        other.execute("PRAGMA journal_mode=WAL")
        other.execute("PRAGMA wal_autocheckpoint=0")

        def mutate(src, target):
            original(src, target)
            if src.name != "plan.json":
                return
            if change == "commit":
                with other:
                    other.execute("INSERT INTO receipts(seen) VALUES(?)", (STAMP.value,))
            elif change == "activity":
                trial.emit(root, "recheck")
            elif change == "stop":
                (root/"STOP").touch()
            else:
                (root/"long-gap.sqlite3").touch()

        monkeypatch.setattr(handoff, "_snapshot", mutate)
        with pytest.raises(ValueError, match="changed during"):
            create(root, dest)
    assert not dest.exists()


def test_wal_commits_preserved_and_tampering_blocks_drill_and_restore(root, tmp_path):
    dest = tmp_path/"safety"
    with closing(sqlite3.connect(root/"pilot.sqlite3")) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA wal_autocheckpoint=0")
        with db:
            db.execute("INSERT INTO receipts(seen) VALUES(?)", (STAMP.value,))
        assert (root/"pilot.sqlite3-wal").stat().st_size > 0
        result = create(root, dest)
        assert result["counts"]["receipts"] == 1
    assert not (dest/"pilot.sqlite3-wal").exists()
    pin = result["manifest_sha256"]
    with pytest.raises(ValueError, match="checksum"):
        checkpoint.recover(dest, "not-the-pin")
    (dest/"activity.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="differ"):
        checkpoint.recover(dest, pin, destination=tmp_path/"target")
    assert not (tmp_path/"target").exists()


@pytest.mark.parametrize("minute", [0, 1, 23, 25, 29, 30, 55])
def test_no_live_reads_near_issuance(root, tmp_path, minute):
    dest = tmp_path/"safety"
    with pytest.raises(ValueError, match="checkpoint window"):
        checkpoint.create(root, dest, clock=lambda: DUE+pd.Timedelta(minutes=minute))
    assert not dest.exists()


def test_timeout_failure_and_no_nesting(root, tmp_path, monkeypatch):
    dest = tmp_path/"safety"
    with pytest.raises(ValueError, match="outside"):
        create(root, root/"copy")
    monkeypatch.setattr(checkpoint, "MAX_READ_SECONDS", 0)
    with pytest.raises(TimeoutError):
        create(root, dest)
    assert not dest.exists()


def test_counts_do_not_expose_payloads(root, tmp_path):
    result = create(root, tmp_path/"safety")
    assert set(result["counts"]) == {"receipts", "events", "attempts", "outlook",
                                    "long_gap", "grid", "outage_baselines", "eligible", "paired"}
    assert str(root) not in json.dumps(result)
