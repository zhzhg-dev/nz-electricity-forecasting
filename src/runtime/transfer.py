"""Portable V5 pilot snapshots. Private, trusted archives only; no keys or models.

The checksum detects accidental corruption, not an attacker who can rewrite both
members. Use local storage (on POSIX, a filesystem supporting hard links).
"""
from contextlib import closing
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile
import zlib

import pandas as pd

from src.v5.service import open_pilot, read_pilot

FORMAT = "nz-uni-pilot-v1"
IMAGE = "pilot.sqlite3"
MANIFEST = "manifest.json"
MAX_IMAGE = 8 * 1024**3


def _checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _schema(db):
    # Besides tables/columns this covers constraints, indexes and append-only triggers.
    return {name: (kind, " ".join(sql.split())) for kind, name, sql in db.execute(
        "SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL")}


def validate_ledger(db):
    """Verify the existing schema, including immutable triggers, without repairing it."""
    with closing(open_pilot(Path(":memory:"))) as pristine:
        expected = _schema(pristine)
    if _schema(db) != expected:
        raise ValueError("Not a compatible V5 pilot ledger")
    if (db.execute("PRAGMA integrity_check").fetchone() != ("ok",)
            or db.execute("PRAGMA foreign_key_check").fetchone()):
        raise ValueError("Pilot integrity check failed")
    return expected


def _describe(image, digest):
    def stamp(value):
        return None if value is None else pd.Timestamp(value, tz="UTC").isoformat()

    with closing(read_pilot(image)) as db:
        expected = validate_ledger(db)
        counts = {name: db.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
                  for name, (kind, _) in expected.items() if kind == "table"}
        issue = db.execute("SELECT max(issue) FROM outlook").fetchone()[0]
        seen = db.execute("SELECT max(seen) FROM receipts").fetchone()[0]
    return dict(format=FORMAT, sha256=digest, size_bytes=image.stat().st_size,
                counts=counts, latest_issue_utc=stamp(issue), latest_receipt_utc=stamp(seen))


def _require_new(path, *, database=False):
    # Stale SQLite journals can alter even a newly restored, verified image.
    for suffix in ("", "-journal", "-shm", "-wal") if database else ("",):
        candidate = path.with_name(path.name + suffix)
        if os.path.lexists(candidate):
            raise FileExistsError(f"Refusing to replace {candidate}")


def _publish(staged, destination):
    # Staging shares the destination filesystem. Windows rename refuses an
    # existing target; POSIX rename would replace it, so publish via link().
    staged.chmod(0o600)
    with staged.open("rb+") as stream:
        os.fsync(stream.fileno())
    if os.name == "nt":
        os.rename(staged, destination)
    else:
        os.link(staged, destination)


def backup(source: Path, destination: Path) -> dict:
    """Snapshot committed state via SQLite, including any uncheckpointed WAL pages."""
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.stat().st_size > MAX_IMAGE:
        raise ValueError("Pilot exceeds the 8 GiB transfer limit")
    _require_new(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        image = Path(scratch)/IMAGE
        try:
            with closing(read_pilot(source)) as db, closing(sqlite3.connect(image)) as copy:
                db.backup(copy, pages=256)
                copy.execute("PRAGMA journal_mode=DELETE")
        except sqlite3.DatabaseError as exc:
            raise ValueError("Cannot snapshot pilot database") from exc
        if image.stat().st_size > MAX_IMAGE:
            raise ValueError("Pilot exceeds the 8 GiB transfer limit")
        manifest = _describe(image, _checksum(image))
        archive = Path(scratch)/"snapshot.zip"
        with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=3) as out:
            out.write(image, IMAGE)
            out.writestr(MANIFEST, json.dumps(manifest, sort_keys=True))
        _publish(archive, destination)
    return manifest


def _verify(snapshot, image):
    try:
        with ZipFile(snapshot) as archive:
            if sorted(archive.namelist()) != [MANIFEST, IMAGE]:
                raise ValueError("Unexpected or missing snapshot member")
            if (archive.getinfo(MANIFEST).file_size > 16384
                    or not 0 < archive.getinfo(IMAGE).file_size <= MAX_IMAGE):
                raise ValueError("Invalid snapshot size")
            meta = json.loads(archive.read(MANIFEST))
            if not isinstance(meta, dict) or meta.get("format") != FORMAT:
                raise ValueError("Unsupported pilot snapshot version")
            # Never extract a member to a user-supplied filename.
            with archive.open(IMAGE) as src, image.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024**2)
        digest = _checksum(image)
        if digest != meta.get("sha256"):
            raise ValueError("Snapshot checksum mismatch")
        if _describe(image, digest) != meta:
            raise ValueError("Snapshot metadata mismatch")
    except (BadZipFile, zlib.error, sqlite3.DatabaseError) as exc:
        raise ValueError("Invalid ZIP or SQLite image") from exc
    return meta


def inspect_snapshot(snapshot: Path) -> dict:
    """Verify the complete archive without installing or opening the destination."""
    with TemporaryDirectory() as scratch:
        return _verify(snapshot, Path(scratch)/IMAGE)


def restore(snapshot: Path, destination: Path) -> dict:
    """Install only into a fresh location. Stop writers before the final cutover."""
    _require_new(destination, database=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        image = Path(scratch)/IMAGE
        manifest = _verify(snapshot, image)
        _require_new(destination, database=True)
        _publish(image, destination)
    return manifest
