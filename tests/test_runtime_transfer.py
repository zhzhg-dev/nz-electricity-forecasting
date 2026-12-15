"""Offline migration checks, including a live writer and failed cutovers."""
from contextlib import closing
from hashlib import sha256
import json
import sqlite3
from zipfile import ZipFile

import pandas as pd
import pytest

from src.ingestion.vintages import connect, record
from src.runtime import transfer
from src.v5.service import open_pilot, read_pilot


def test_snapshot_reads_committed_wal_and_restores_once(tmp_path):
    src = tmp_path/"source #1.sqlite3"
    target = tmp_path/"cloud"/"pilot.sqlite3"
    archive = tmp_path/"offline"/"pilot.zip"
    issue = pd.Timestamp("2026-02-01T03:00:00Z")
    seen = issue - pd.Timedelta(minutes=5)
    loads = pd.Series([1234.], index=[issue - pd.Timedelta(hours=1)])
    with closing(open_pilot(src)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        record(db, loads, seen, b"fixture", "fixture")
        with db:
            db.execute("INSERT INTO outlook VALUES (?, ?, ?, 'review', '{}')",
                       (issue.value, seen.value, seen.value))
        db.execute("INSERT INTO attempts VALUES (1, ?, ?, 'failed', 'source')",
                   (issue.value, seen.value))
        info = transfer.backup(src, archive)
        db.commit()
        assert db.execute("SELECT count(*) FROM attempts").fetchone() == (1,)

    assert info["counts"]["attempts"] == 0
    assert info["counts"]["outlook"] == info["counts"]["events"] == 1
    assert info["latest_issue_utc"] == issue.isoformat()
    assert info["latest_receipt_utc"] == seen.isoformat()
    assert info == transfer.inspect_snapshot(archive) == transfer.restore(archive, target)
    assert info["size_bytes"] == target.stat().st_size
    with closing(read_pilot(target)) as db:
        assert db.execute("SELECT mw FROM events").fetchone() == (1234.,)
    with closing(sqlite3.connect(target)) as db, pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM outlook")
    with pytest.raises(FileExistsError):
        transfer.backup(src, archive)
    with pytest.raises(FileExistsError):
        transfer.restore(archive, target)
    assert transfer.inspect_snapshot(archive) == info


def test_missing_source_and_wrong_schema_do_not_publish(tmp_path):
    src, archive = tmp_path/"missing.db", tmp_path/"pilot.zip"
    with pytest.raises(FileNotFoundError):
        transfer.backup(src, archive)
    assert not src.exists()
    with closing(connect(src)):  # Similar V1 schema, not a V5 pilot
        pass
    with pytest.raises(ValueError, match="compatible"):
        transfer.backup(src, archive)
    with closing(open_pilot(src)) as db:
        db.execute("DROP TRIGGER stop_UPDATE_outlook")
    with pytest.raises(ValueError, match="compatible"):
        transfer.backup(src, archive)
    assert not archive.exists()


def test_corruption_and_size_limit(tmp_path, monkeypatch):
    source = tmp_path/"pilot.db"
    archive = tmp_path/"snapshot.zip"
    source.write_bytes(b"not a database"*100)
    with pytest.raises(ValueError):
        transfer.backup(source, archive)
    assert not archive.exists()
    with pytest.raises(ValueError):
        transfer.inspect_snapshot(source)
    monkeypatch.setattr(transfer, "MAX_IMAGE", 128)
    with pytest.raises(ValueError, match="limit"):
        transfer.backup(source, archive)


@pytest.mark.parametrize("change", ["checksum", "counts", "format", "path", "sqlite"])
def test_damaged_or_unexpected_members_never_installed(tmp_path, change):
    src, valid, damaged = (tmp_path/name for name in ("pilot.db", "valid.zip", "damaged.zip"))
    with closing(open_pilot(src)):
        pass
    info = transfer.backup(src, valid)
    with ZipFile(valid) as original, ZipFile(damaged, "x") as out:
        image = original.read(transfer.IMAGE)
        if change == "checksum":
            image += b"changed"
        elif change == "counts":
            info["counts"]["attempts"] += 1
        elif change == "format":
            info["format"] = "unknown"
        elif change == "path":
            out.writestr("../intruder", b"x")
        else:
            image = b"not a database"
            info.update(sha256=sha256(image).hexdigest(), size_bytes=len(image))
        out.writestr(transfer.IMAGE, image)
        out.writestr(transfer.MANIFEST, json.dumps(info))
    target = tmp_path/"destination.db"
    with pytest.raises(ValueError):
        transfer.restore(damaged, target)
    assert not target.exists() and not (tmp_path/"intruder").exists()


def test_reject_stale_sidecar_and_racing_destination(tmp_path, monkeypatch):
    src, archive, target = (tmp_path/name for name in ("source.db", "data.zip", "new.db"))
    with closing(open_pilot(src)):
        pass
    transfer.backup(src, archive)
    (tmp_path/"old.db-wal").write_bytes(b"stale")
    with pytest.raises(FileExistsError):
        transfer.restore(archive, tmp_path/"old.db")
    publish = transfer._publish

    def race(staged, destination):
        destination.write_bytes(b"occupied")
        publish(staged, destination)

    monkeypatch.setattr(transfer, "_publish", race)
    with pytest.raises(FileExistsError):
        transfer.restore(archive, target)
    assert target.read_bytes() == b"occupied"
