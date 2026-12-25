"""Offline recovery points for one private V6 trial; no pause, network or collector."""
import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import time

import pandas as pd

from src.config import PATHS
from src.v5 import service
from src.v6 import handoff, trial

# A checkpoint is a safety copy, not a live handoff. Do not compete with issuance.
GUARD = pd.Timedelta(minutes=2)
MAX_READ_SECONDS = 45
TEXT = ("activity.jsonl", "plan.json")


def _private(source, destination):
    if source.is_symlink() or not source.is_dir():
        raise ValueError("Expected a local trial directory")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    target = destination.resolve()
    if target.is_relative_to(PATHS.root) or target.is_relative_to(source.resolve()):
        raise ValueError("Choose a new private directory outside the repository and source")
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)


def _identity(path):
    info = handoff._regular(path).stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _state(root, connections):
    # data_version only makes sense compared with itself on the SAME open
    # connection. This also catches WAL commits that leave the main file unchanged.
    return dict(names=handoff._names(root), stopped=os.path.lexists(root/"STOP"),
                files={name: _identity(root/name) for name in (*TEXT, *connections)},
                text={name: handoff._sha(root/name) for name in TEXT},
                versions={name: db.execute("PRAGMA data_version").fetchone()[0]
                          for name, db in connections.items()})


def _safe_slot(stamp, plan):
    if stamp >= plan.finish+GUARD:
        return
    boundary = stamp.floor(trial.SLOT)
    if not boundary+GUARD <= stamp < boundary+trial.SLOT-trial.MARGIN-GUARD:
        raise ValueError("Outside checkpoint window: use minutes 02-22 or 32-52")


def _copy_committed(root, folder, clock):
    """Get a common quiet cut across all ledgers. Never acquire the writer's lock."""
    start = clock()
    plan = trial.load_plan(root)
    _safe_slot(start, plan)
    limit = time.monotonic()+MAX_READ_SECONDS

    def progress(*_):
        if time.monotonic() >= limit:
            raise TimeoutError("Checkpoint read exceeded its budget")

    with ExitStack() as stack:
        names = handoff._names(root)
        sources = {name: stack.enter_context(closing(service.read_pilot(handoff._regular(root/name))))
                   for name in sorted(names-set(TEXT))}
        before = _state(root, sources)
        if before['names'] != names or trial.load_plan(root) != plan:
            raise ValueError("Trial changed before checkpoint")
        for name in TEXT:
            handoff._snapshot(root/name, folder/name)
        for name, db in sources.items():
            progress()
            with closing(sqlite3.connect(folder/name)) as dest:
                db.backup(dest, pages=256, progress=progress, sleep=0.05)
                dest.execute("PRAGMA journal_mode=DELETE")
            (folder/name).chmod(0o600)
        if before != _state(root, sources) or any(
                handoff._sha(folder/name) != before['text'][name] for name in TEXT):
            raise ValueError("Trial changed during checkpoint; retry between windows")
        finish = clock()
        progress()
        if finish < start or finish-start >= pd.Timedelta(seconds=MAX_READ_SECONDS):
            raise ValueError("Checkpoint clock changed")
        _safe_slot(finish, plan)
    return finish


def _publish(folder, destination, members):
    # No replacement. Publish STOP first and the checked manifest last, so a
    # partial destination is unusable and no recovery command starts a writer.
    destination.mkdir(mode=0o700)
    for name in ("STOP", *sorted(members), handoff.MANIFEST):
        os.rename(folder/name, destination/name)


def _inventory(root, stamp):
    """Exercise what the actual private service would read from a restored copy."""
    plan = trial.load_plan(root)
    report = trial.report(root, plan, stamp)
    grid, gap = report["grid_signal"], report["long_gap"]
    outages = grid.get("outage_6h", {})
    for section in (grid, gap, outages, grid.get("nowcast", {}), report["outage"]):
        if section.get("mode") == "unavailable":
            raise ValueError("Restored diagnostics unavailable")
    with closing(service.read_pilot(root/"pilot.sqlite3")) as db:
        counts = {name: db.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
                  for name in ("receipts", "events", "attempts", "outlook")}
    return dict(**counts, long_gap=gap["total"], grid=grid.get("windows", 0),
                outage_baselines=outages.get("recorded", 0),
                eligible=report["delivery"]["eligible"], paired=report["paired"])


def create(source, destination, *, clock=service.now):
    """Make an immutable-by-convention recovery point, never a second running host."""
    _private(source, destination)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp)/"paused"
        folder.mkdir(mode=0o700)
        (folder/"STOP").touch(mode=0o600)
        stamp = _copy_committed(source, folder, clock)
        meta = handoff._describe(folder)
        manifest = folder/handoff.MANIFEST
        manifest.write_bytes(json.dumps(meta, sort_keys=True).encode("utf-8"))
        manifest.chmod(0o600)
        pin = handoff._sha(manifest)
        handoff.verify(folder, pin)
        counts = _inventory(folder, stamp)
        _publish(folder, destination, meta["files"])
    return dict(mode="private_checkpoint", paused_copy=True, as_of_utc=stamp.isoformat(),
                plan_sha256=meta["plan_sha256"], manifest_sha256=pin, counts=counts)


def recover(snapshot, pin, *, destination=None):
    """Rehearse on a fresh copy or install it paused. Never resume or overwrite."""
    meta = handoff.verify(snapshot, pin)
    if destination is not None:
        _private(snapshot, destination)
    parent = snapshot.parent if destination is None else destination.parent
    with TemporaryDirectory(dir=parent) as tmp:
        folder = Path(tmp)/"paused"
        folder.mkdir(mode=0o700)
        (folder/"STOP").touch(mode=0o600)
        for name in (*meta["files"], handoff.MANIFEST):
            shutil.copyfile(handoff._regular(snapshot/name), folder/name)
            (folder/name).chmod(0o600)
        # Verify the actual recovered bytes against the caller's original pin.
        handoff.verify(folder, pin)
        stamp = service.now()
        counts = _inventory(folder, stamp)
        if destination is not None:
            _publish(folder, destination, meta["files"])
    return dict(mode="drill" if destination is None else "restored_paused",
                as_of_utc=stamp.isoformat(), started_collector=False,
                plan_sha256=meta["plan_sha256"], manifest_sha256=pin, counts=counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    create_cmd = actions.add_parser("create", help="Save a new private recovery point between windows")
    create_cmd.add_argument("destination", type=Path)
    create_cmd.add_argument("--root", type=Path, default=trial.ROOT)
    for action in ("drill", "restore"):
        sub = actions.add_parser(action)
        sub.add_argument("snapshot", type=Path)
        sub.add_argument("--sha256", required=True, help="Manifest digest returned by create")
        if action == "restore":
            sub.add_argument("destination", type=Path, help="New, private, paused destination")
    args = parser.parse_args(argv)
    if args.action == "create":
        result = create(args.root, args.destination)
    else:
        result = recover(args.snapshot, args.sha256, destination=getattr(args, "destination", None))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
