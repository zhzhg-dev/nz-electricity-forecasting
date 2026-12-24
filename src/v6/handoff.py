"""Transfer a paused, trusted V6 trial to a new private directory. Never start it."""
import argparse
from contextlib import closing
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

from src.config import PATHS
from src.runtime.state import writer
from src.runtime.transfer import validate_ledger
from src.v5 import profile, service
from src.v6 import gap_shadow, grid_signal, trial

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


def _check_data(root, names):
    plan = trial.load_plan(root)
    if (plan.version, plan.point_version) != (profile.load()[0], trial.weight_version()):
        raise ValueError("Restore matching models before moving this trial")
    with (root/"activity.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if any(event[key] != value for key, value in plan.fields().items() if key in event):
                raise ValueError("Activity log does not match the trial calendar")
            if (event.get("event") == "long_gap_shadow" and event.get("state") == "recorded"
                    and gap_shadow.FILE not in names):
                raise ValueError("Missing recorded long-gap history")
            if event.get("event") == "grid_signal" and grid_signal.FILE not in names:
                raise ValueError("Missing recorded grid history")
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
                for issue, raw in side.execute("SELECT issue,payload FROM estimates"):
                    row = json.loads(raw)
                    if (row["plan_sha256"] != fingerprint
                            or trial.utc(row["issue_utc"]).value != issue):
                        raise ValueError("Long-gap plan mismatch")
            else:
                _bound(side, "signals", plan)
                plans = set(side.execute("SELECT DISTINCT plan FROM switches"))
                if plans != {(fingerprint,)}:
                    raise ValueError("Grid plan mismatch")
                for issue, raw in side.execute("SELECT issue,payload FROM signals"):
                    if trial.utc(json.loads(raw)["issue_utc"]).value != issue:
                        raise ValueError("Grid issue mismatch")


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
