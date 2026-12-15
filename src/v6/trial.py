"""Bounded, restartable V5 field trial. No OS scheduler, remote writes or automatic promotion."""
import argparse
from contextlib import closing
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
import time

import pandas as pd

from src.config import PATHS
from src.ingestion.vintages import as_of, utc
from src.models.demand_v2 import SLOT
from src.runtime.audit import audit
from src.runtime.state import writer
from src.v5 import collector, profile, service
from src.v5.nhits import weight_version

ROOT = service.DATABASE.parent if "NZ_PILOT_DIR" in os.environ else PATHS.interim/"trial-v6"
SLOTS = 30*48
LOCK = 13*SLOT + service.LABEL_AGE
MARGIN = pd.Timedelta(minutes=5)


@dataclass(frozen=True)
class Plan:
    first: pd.Timestamp
    version: str
    point_version: str

    @property
    def last(self):
        return self.first+(SLOTS-1)*SLOT

    @property
    def finish(self):
        return self.last+LOCK

    def fields(self):
        return dict(first_issue_utc=self.first.isoformat(), last_issue_utc=self.last.isoformat(),
                    lock_utc=self.finish.isoformat(), planned=SLOTS, version=self.version,
                    point_version=self.point_version)


def load_plan(root):
    data = json.loads((root/"plan.json").read_bytes())
    plan = Plan(utc(data["first_issue_utc"]), data["version"], data["point_version"])
    if data != plan.fields() or plan.first != plan.first.floor(SLOT):
        raise ValueError("Inconsistent trial calendar")
    return plan


def initialise(root, stamp):
    if (root/"pilot.sqlite3").exists():
        raise FileExistsError("Use an empty trial directory, not an existing ledger")
    first = collector.next_start(stamp).ceil(SLOT)
    plan = Plan(first, profile.load()[0], weight_version())
    with (root/"plan.json").open("x", encoding="utf8") as output:
        json.dump(plan.fields(), output, indent=2)
    return plan


def report(root, plan, stamp):
    db_path = root/"pilot.sqlite3"
    stop = min(stamp.floor(SLOT), plan.last)
    end = min((stamp-LOCK).floor(SLOT), plan.last)
    mature = pd.date_range(plan.first, end, freq=SLOT)
    phase = "finished" if stamp >= plan.finish else "follow_up" if stamp >= plan.last else "field"
    out = dict(**plan.fields(), as_of_utc=stamp.isoformat(), phase=phase, release="hold",
               matured=len(mature), paired=0)
    with closing(service.read_pilot(db_path)) as db:
        db.execute("BEGIN")
        out["delivery"] = audit(db, stop, days=30, since=plan.first)
        seen = service.receipt(db)
        out["last_receipt_utc"] = pd.Timestamp(seen[0],tz="UTC").isoformat() if seen else None
        last = as_of(db, stamp).last_valid_index() if seen else None
        out["last_reading_end_utc"] = (last+SLOT).isoformat() if last is not None else None
        out["reading_age_minutes"] = round((stamp-last-SLOT).total_seconds()/60, 1) if last is not None else None
        attempt = db.execute("SELECT issue,state,reason FROM attempts WHERE finished<=? "
                             "ORDER BY finished DESC,id DESC LIMIT 1", (stamp.value,)).fetchone()
        if attempt:
            out["last_attempt"] = dict(issue_utc=pd.Timestamp(attempt[0], tz="UTC").isoformat(),
                                       state=attempt[1], reason=attempt[2])
        if len(mature):
            out.update(service.score(db, mature))
    return out


def emit(root, kind, **details):
    event = dict(at_utc=service.now().isoformat(), event=kind, **details)
    with (root/"activity.jsonl").open("a", encoding="utf8") as log:
        log.write(json.dumps(event)+"\n")
    print(json.dumps(event), flush=True)


def windows(plan, clock, wait, stopped):
    """Stream only unexpired windows, bounded by the original plan even on resume."""
    due = plan.first
    while not stopped():
        stamp = clock()
        if stamp >= plan.finish:
            return
        due = max(due, stamp.floor(SLOT)+SLOT)
        if stamp < due-MARGIN:
            wait(min(10., (due-MARGIN-stamp).total_seconds()))
            continue
        yield due
        due += SLOT


def collect(root, db, plan, new):
    stopped = (root/"STOP").exists
    if new and plan.first-service.now() > MARGIN+pd.Timedelta(minutes=1):
        # Probe the source once at startup. No forecast is issued or credited.
        try:
            result = collector.ingest(db)
            emit(root, "source_probe", last_end_utc=result["last_end_utc"],
                 delay_minutes=result["delay_minutes"])
        except (OSError, ValueError, RuntimeError) as exc:
            emit(root, "probe_failed", error=type(exc).__name__)
    for due in windows(plan, service.now, time.sleep, stopped):
        try:
            if due <= plan.last:
                result = service.observe(db, collector.ingest, clock=service.now,
                                         expected_issue=due)
                emit(root, "issue_attempt", **result)
            else:
                info = collector.ingest(db)
                emit(root, "follow_up", last_end_utc=info["last_end_utc"])
        except (OSError, ValueError, RuntimeError) as exc:
            emit(root, "failed", due_utc=due.isoformat(), error=type(exc).__name__)
    emit(root, "stopped" if stopped() else "finished")


def run(root, new):
    db_path = root/"pilot.sqlite3"
    with writer(db_path):
        if new:
            plan = initialise(root, service.now())
        else:
            plan = load_plan(root)
            if not db_path.is_file():
                raise FileNotFoundError("Missing trial ledger; restore before resuming")
            if (plan.version,plan.point_version) != (profile.load()[0],weight_version()):
                raise ValueError("Restore the original model versions before resuming")
            if service.now() >= plan.finish:
                raise ValueError("This trial has ended")
            (root/"STOP").unlink(missing_ok=True)
        with closing(service.open_pilot(db_path)) as db:
            emit(root, "started" if new else "resumed", pid=os.getpid(), **plan.fields())
            collect(root, db, plan, new)


def status(root):
    if not (root/"plan.json").is_file():
        return {"phase":"not_started", "release":"hold"}
    plan = load_plan(root)
    data = report(root, plan, service.now())
    # Read the writer's OS-backed lock, not a PID that might have been reused.
    with closing(sqlite3.connect(root/"pilot.writer.sqlite3", timeout=0)) as db:
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            data["writer_active"] = True
        else:
            data["writer_active"] = False
    data["stop_requested"] = (root/"STOP").exists()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start","status","stop","resume"])
    action = parser.parse_args().action
    if action == "status":
        print(json.dumps(status(ROOT), indent=2, allow_nan=False))
    elif action == "stop":
        load_plan(ROOT)
        (ROOT/"STOP").touch()
        print("Stop requested. No data removed. Check status after the current fetch.")
    else:
        run(ROOT, new=action == "start")


if __name__ == "__main__":
    main()
