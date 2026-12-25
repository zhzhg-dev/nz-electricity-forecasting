"""Optional post-field observation bridge. No forecasting, scoring or V6 ledger writes."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace

import pandas as pd

from src.ingestion import vintages
from src.models.demand_v2 import SLOT, ZONE
from src.runtime.state import writer
from src.v5 import collector, service
from src.v6 import grid_signal, handoff, transport, transpower, trial

DURATION = 30*48
FILE = "continuity.sqlite3"


def _folder(root):
    return root.with_name(root.name+"-observations")


def _calendar(plan):
    return SimpleNamespace(first=plan.last+SLOT, finish=plan.last+DURATION*SLOT)


def _pin(root):
    handoff._regular(root/"pilot.sqlite3")
    return handoff._sha(root/"plan.json")


def _enrolled(root, plan, due, stamp):
    """No activation probe; never turn a previously disabled sensor back on."""
    path = root/grid_signal.FILE
    if not path.is_file():
        return False
    try:
        with closing(service.read_pilot(path)) as db:
            changes = grid_signal._settings(db, plan, stamp)
    except (sqlite3.Error, ValueError, OSError):
        # The optional grid ledger cannot establish consent. EMI stays independent.
        return False
    return bool(changes and changes[-1][1] and changes[-1][0] <= (due-trial.MARGIN).value)


def _verify(db, pin):
    if db.execute("SELECT original_plan FROM bridge").fetchall() != [(pin,)]:
        raise ValueError("Observation plan mismatch")


def _init(db, pin):
    db.executescript("""
        CREATE TABLE bridge (id INTEGER PRIMARY KEY CHECK(id=1), original_plan TEXT NOT NULL);
        CREATE TABLE requests (due INTEGER NOT NULL, source TEXT NOT NULL,
            started INTEGER NOT NULL CHECK(started < due), PRIMARY KEY(due,source));
        CREATE TABLE results (due INTEGER NOT NULL, source TEXT NOT NULL,
            finished INTEGER NOT NULL, state TEXT NOT NULL, detail TEXT NOT NULL,
            PRIMARY KEY(due,source), FOREIGN KEY(due,source) REFERENCES requests(due,source));
    """)
    with db:
        db.execute("INSERT INTO bridge VALUES(1,?)", (pin,))
        for table in ("bridge", "requests", "results"):
            for op in ("UPDATE", "DELETE"):
                db.execute(f"""CREATE TRIGGER immutable_{table}_{op} BEFORE {op} ON {table}
                               BEGIN SELECT RAISE(ABORT, 'Immutable observation'); END""")


def _observe(db, source, due, clock, stopped):
    """Claim before I/O. A crash can lose an observation, but cannot duplicate the call."""
    start = clock()
    if stopped() or not due-trial.MARGIN <= start <= due-grid_signal.RESERVE:
        return
    with db:
        if not db.execute("INSERT OR IGNORE INTO requests VALUES(?,?,?)",
                          (due.value, source, start.value)).rowcount:
            return
    if stopped() or not start <= clock() <= due-grid_signal.RESERVE:
        return
    try:
        if source == "grid":
            info = transpower.bounded_fetch(clock)
            seen = vintages.utc(info["received_utc"])
        else:
            report = transport._download(min(45, (due-start).total_seconds()-9),
                                         False, collector.FULL_DAYS)
            seen = report[1]
        if stopped() or not start <= seen <= clock() < due:
            return
        if source == "emi":
            info = vintages.record(db, *report)
        state = "received"
    except (OSError, RuntimeError, ValueError) as exc:
        info, state = {"error": type(exc).__name__}, "failed"
    with db:
        db.execute("INSERT INTO results VALUES(?,?,?,?,?)",
                   (due.value, source, clock().value, state, json.dumps(info, allow_nan=False)))


def _monitor(root, plan, pin, db, *, grid, clock, wait):
    calendar = _calendar(plan)

    def stopped():
        return ((root/"STOP").exists() or (_folder(root)/"STOP").exists()
                or _pin(root) != pin)

    for due in trial.windows(calendar, clock, wait, stopped):
        if not calendar.first <= due <= calendar.finish:
            return
        # EMI gets first use of the time budget on late wake-ups. The download
        # helpers reject overlaps themselves, even if a previous thread is busy.
        if due > plan.finish:
            _observe(db, "emi", due, clock, stopped)
        if grid:
            def disabled():
                return stopped() or not _enrolled(root, plan, due, clock())

            _observe(db, "grid", due, clock, disabled)


def run(root, pin, *, grid=False, clock=service.now, wait=time.sleep):
    """Explicit foreground opt-in only. Restarting does not extend the 30 days."""
    if _pin(root) != pin:
        raise ValueError("Observation plan mismatch")
    plan = trial.load_plan(root)
    if not plan.last <= clock() < _calendar(plan).finish:
        raise ValueError("Observation bridge is outside its fixed calendar")
    folder = _folder(root)
    if folder.is_symlink() or (root/"STOP").exists() or (folder/"STOP").exists():
        raise ValueError("Source or observation folder unavailable or paused")
    folder.mkdir(mode=0o700, exist_ok=True)
    path = folder/FILE
    with writer(path):
        if os.path.lexists(path):
            with closing(service.read_pilot(handoff._regular(path))) as existing:
                _verify(existing, pin)
        else:
            if any(folder.glob(FILE+"-*")):
                raise ValueError("Unexpected observation database journal")
            with closing(vintages.connect(path)) as db:
                _init(db, pin)
            path.chmod(0o600)
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=rw", uri=True, timeout=2)) as db:
            db.executescript("PRAGMA foreign_keys=ON; PRAGMA recursive_triggers=ON;")
            _verify(db, pin)
            _monitor(root, plan, pin, db, grid=grid, clock=clock, wait=wait)


def status(root, stamp=None):
    """Reconcile overlap from the original in-window receipts, never from late revisions."""
    pin = _pin(root)
    plan = trial.load_plan(root)
    calendar = _calendar(plan)
    now = service.now() if stamp is None else vintages.utc(stamp)
    stop = min(now.floor(SLOT), calendar.finish)
    elapsed = max(0, (stop-plan.last)//SLOT)
    overlap = min(plan.finish, stop)
    shared = max(0, (overlap-plan.last)//SLOT)
    hits = set()
    if shared:
        with closing(service.read_pilot(root/"pilot.sqlite3")) as db:
            for (seen,) in db.execute("SELECT seen FROM receipts WHERE seen>=? AND seen<?",
                                      ((calendar.first-trial.MARGIN).value, overlap.value)):
                received = pd.Timestamp(seen, tz="UTC")
                due = received.floor(SLOT)+SLOT
                if due-trial.MARGIN <= received < due:
                    hits.add(due)
    path = _folder(root)/FILE
    own = {source: dict(attempted=0, received=0, failed=0, unfinished=0)
           for source in ("emi", "grid")}
    if os.path.lexists(path):
        with closing(service.read_pilot(handoff._regular(path))) as db:
            db.execute("BEGIN")
            _verify(db, pin)
            for due, source, state, started in db.execute(
                    "SELECT due,source,state,started FROM requests LEFT JOIN results USING(due,source) "
                    "WHERE due<=?", (stop.value,)):
                if (source not in own or due % SLOT.value or due < calendar.first.value
                        or (source == "emi" and due <= plan.finish.value)):
                    raise ValueError("Invalid observation history")
                if source == "emi":
                    # A crash can interrupt the tiny gap between committing an EMI
                    # receipt and its result. The receipt is authoritative, without
                    # repairing the ledger or repeating a network call.
                    n = db.execute("SELECT count(*) FROM receipts WHERE seen>=? AND seen<?",
                                   (started, due)).fetchone()[0]
                    if n > 1 or (state is not None and (state == "received") != bool(n)):
                        raise ValueError("Observation result conflicts with receipt")
                    if n:
                        state = "received"
                own[source]["attempted"] += 1
                own[source][state or "unfinished"] += 1
    return dict(mode="observations_only", release="hold", trial_credit=0, plan_sha256=pin,
                phase="waiting" if now < plan.last else "ended" if now >= calendar.finish else
                "shared_emi" if now < plan.finish else "separate_emi",
                first_nz=calendar.first.tz_convert(ZONE).isoformat(),
                first_own_emi_nz=(plan.finish+SLOT).tz_convert(ZONE).isoformat(),
                last_nz=calendar.finish.tz_convert(ZONE).isoformat(), elapsed=elapsed,
                v6_emi=dict(due=shared, received=len(hits), missing=shared-len(hits)),
                own_emi=dict(due=elapsed-shared, **own["emi"]), grid=own["grid"],
                ledger_exists=path.is_file(), stopped=(_folder(root)/"STOP").exists() or (root/"STOP").exists())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.ROOT)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("status")
    start = commands.add_parser("run", help="Explicit foreground observation, no delivery")
    start.add_argument("--plan-sha256", required=True)
    start.add_argument("--grid", action="store_true", help="Only for an already-enabled grid study")
    args = parser.parse_args(argv)
    if args.action == "run":
        run(args.root, args.plan_sha256, grid=args.grid)
    print(json.dumps(status(args.root), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
