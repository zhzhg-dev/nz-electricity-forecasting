"""Transfer a paused, trusted V6 trial to a new private directory. Never start it."""
import argparse
from contextlib import closing
from hashlib import file_digest
import json
from math import isclose, isfinite
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

from src.config import PATHS
from src.runtime.state import writer
from src.runtime.transfer import validate_ledger
from src.v5 import profile, service
from src.v6 import gap_shadow, grid_signal, now_live, outage_sensor, transpower, trial

REQUIRED = {"plan.json", "activity.jsonl", "pilot.sqlite3"}
OPTIONAL = {gap_shadow.FILE, grid_signal.FILE}
MANIFEST = "manifest.json"
FORMAT = "nz-uni-paused-trial-v1"


def _regular(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path.name}")
    return path


def _sha(path):
    with _regular(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _paused(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Use a private local directory")
    _regular(root/"STOP")


def _names(root):
    return REQUIRED | {name for name in OPTIONAL if os.path.lexists(root/name)}


def _bound(db, table, plan):
    if db.execute(f"SELECT 1 FROM {table} WHERE issue<? OR issue>? OR issue%? != 0 LIMIT 1",
                  (plan.first.value, plan.last.value, trial.SLOT.value)).fetchone():
        raise ValueError(f"Foreign issue in {table}")


def _consistent(stored, replay):
    """Only numerical prediction roundoff may differ across operating systems."""
    if not isinstance(replay, dict) or stored.keys() != replay.keys():
        return False
    for key, expected in replay.items():
        value = stored[key]
        if isinstance(expected, float):
            if (not isinstance(value, float) or not isfinite(value)
                    or not isclose(value, expected, rel_tol=0, abs_tol=1e-7)):
                return False
        elif type(value) is not type(expected) or value != expected:
            return False
    return True


def _check_outages(db, plan, rows):
    """Reproduce saved points from their own receipt cutoff, never from today's values."""
    for i, row in enumerate(rows):
        if "outage_6h" not in row:  # Legacy and non-outage receipts are not backfilled.
            continue
        try:
            saved = row["outage_6h"]
            issue, received = trial.utc(row["issue_utc"]), trial.utc(row["received_utc"])
            observed = trial.utc(row["observed_utc"])
            if (row["state"] != "unmatched" or "version" in row
                    or not observed <= received <= observed+transpower.AGE_LIMIT
                    or received > trial.utc(row["finished_utc"])
                    or outage_sensor._failure(db, issue, received) is None):
                raise ValueError("Outage receipt or failure mismatch")
            if saved["state"] == "withheld":
                # A recorded exception may not be reproducible on the new host.
                if (set(saved) != {"state", "reason"} or not isinstance(saved["reason"], str)
                        or not saved["reason"]):
                    raise ValueError("Invalid withheld outage")
                continue
            # A paired copy of the same wrong input digest is still wrong. Reconstruct
            # both estimates using only earlier grid rows and contemporaneous EMI data.
            current = now_live.estimate(db, rows[:i], row)
            if (not _consistent(row["nowcast"], current)
                    or not _consistent(saved, outage_sensor.estimate(db, plan, row))):
                raise ValueError("Outage estimation mismatch")
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid outage history") from exc


def _check_data(root, names):
    plan = trial.load_plan(root)
    if (plan.version, plan.point_version) != (profile.load()[0], trial.weight_version()):
        raise ValueError("Restore matching models before moving this trial")
    logged_gaps, logged_signals = set(), set()
    with (root/"activity.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if any(event[key] != value for key, value in plan.fields().items() if key in event):
                raise ValueError("Activity log does not match the trial calendar")
            if event.get("event") == "long_gap_shadow" and event.get("state") == "recorded":
                if gap_shadow.FILE not in names:
                    raise ValueError("Missing recorded long-gap history")
                if "due_utc" in event:
                    logged_gaps.add(trial.utc(event["due_utc"]).value)
            if event.get("event") == "grid_signal":
                if grid_signal.FILE not in names:
                    raise ValueError("Missing recorded grid history")
                if "due_utc" in event and event.get("state") not in (None, "missed"):
                    logged_signals.add((trial.utc(event["due_utc"]).value, event["state"]))
    with closing(service.read_pilot(root/"pilot.sqlite3")) as db:
        validate_ledger(db)
        for table in ("attempts", "outlook"):
            _bound(db, table, plan)

    fingerprint = gap_shadow.plan_id(plan)
    for filename in names & OPTIONAL:
        with closing(service.read_pilot(root/filename)) as side:
            if side.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise ValueError("Damaged sidecar")
            if filename == gap_shadow.FILE:
                _bound(side, "estimates", plan)
                for issue, finished, raw in side.execute("SELECT issue,finished,payload FROM estimates"):
                    row = json.loads(raw)
                    if (row["plan_sha256"] != fingerprint
                            or trial.utc(row["issue_utc"]).value != issue
                            or not issue-trial.MARGIN.value <= finished < issue):
                        raise ValueError("Long-gap plan mismatch")
                    logged_gaps.discard(issue)
            else:
                _bound(side, "signals", plan)
                plans = set(side.execute("SELECT DISTINCT plan FROM switches"))
                if plans != {(fingerprint,)}:
                    raise ValueError("Grid plan mismatch")
                rows = grid_signal._history(side, plan.last)
                if side.execute("SELECT count(*) FROM signals").fetchone()[0] != len(rows):
                    raise ValueError("invalid_grid_record_time")
                grid_signal.verify_matches(root, plan, rows)
                for row in rows:
                    logged_signals.discard((trial.utc(row["issue_utc"]).value, row["state"]))
                with closing(service.read_pilot(root/"pilot.sqlite3")) as db:
                    _check_outages(db, plan, rows)
    if logged_gaps:
        raise ValueError("missing_long_gap_match in recorded history")
    if logged_signals:
        raise ValueError("Missing recorded grid history")


def _describe(root):
    names = _names(root)
    checksums = {name: _sha(root/name) for name in sorted(names)}
    return dict(format=FORMAT, plan_sha256=checksums["plan.json"], files=checksums)


def verify(destination: Path, fingerprint: str) -> dict:
    """The manifest hash must arrive separately from the trusted source."""
    _paused(destination)
    manifest = destination/MANIFEST
    if _sha(manifest) != fingerprint:
        raise ValueError("Manifest checksum mismatch")
    names = _names(destination)
    if {file.name for file in destination.iterdir()} != names | {"STOP", MANIFEST}:
        raise ValueError("Unexpected handoff files, SQLite journal or incomplete copy")
    result = _describe(destination)
    if result != json.loads(manifest.read_bytes()):
        raise ValueError("Transferred files differ from the source")
    _check_data(destination, names)
    return result


def _snapshot(source, target):
    if source.suffix == ".sqlite3":
        # A raw file copy could silently omit committed WAL pages.
        with closing(service.read_pilot(source)) as db, closing(sqlite3.connect(target)) as clone:
            db.backup(clone, pages=256)
            clone.execute("PRAGMA journal_mode=DELETE")
    else:
        shutil.copyfile(source, target)
    target.chmod(0o600)


def export(source: Path, destination: Path) -> str:
    """Explicitly paused only; keep both hosts stopped during the handoff."""
    _paused(source)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    if (destination.resolve().is_relative_to(PATHS.root)
            or destination.resolve().is_relative_to(source.resolve())):
        raise ValueError("Use a new private folder outside the repository and source")
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with writer(source/"watchdog.sqlite3"), writer(source/"pilot.sqlite3"):
        _paused(source)
        names = _names(source)
        with TemporaryDirectory(dir=destination.parent) as tmp:
            folder = Path(tmp)/"paused"
            folder.mkdir(mode=0o700)
            (folder/"STOP").touch(mode=0o600)
            for name in names:
                _snapshot(_regular(source/name), folder/name)
            manifest = folder/MANIFEST
            manifest.write_bytes(json.dumps(_describe(folder), sort_keys=True).encode("utf-8"))
            manifest.chmod(0o600)
            fingerprint = _sha(manifest)
            verify(folder, fingerprint)
            _paused(source)
            if _names(source) != names or any(
                    _sha(source/name) != _sha(folder/name) for name in ("plan.json", "activity.jsonl")):
                raise ValueError("The source changed during export")
            # Exclusive creation even if another export targeted this path.
            # STOP first, manifest last: a partial copy can never pass verification.
            destination.mkdir(mode=0o700)
            for name in ("STOP", *sorted(names), MANIFEST):
                os.rename(folder/name, destination/name)
    return fingerprint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    copy = actions.add_parser("export")
    copy.add_argument("destination", type=Path)
    copy.add_argument("--root", type=Path, default=trial.ROOT)
    check = actions.add_parser("verify")
    check.add_argument("destination", type=Path)
    check.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    if args.action == "export":
        print("manifest_sha256="+export(args.root, args.destination))
    else:
        meta = verify(args.destination, args.sha256)
        print("Verified and still paused. plan_sha256="+meta["plan_sha256"])


if __name__ == "__main__":
    main()
