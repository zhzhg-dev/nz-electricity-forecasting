"""Bounded V5 field trial. No remote writes or automatic promotion."""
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
from src.runtime.state import WriterBusy, writer
from src.runtime.transfer import validate_ledger
from src.v5 import collector, profile, service
from src.v5.nhits import weight_version
from src.v6 import feed_audit, gap_shadow, grid_signal, outage, transport, transpower

ROOT = service.DATABASE.parent if "NZ_PILOT_DIR" in os.environ else PATHS.interim/"trial-v6"
SLOTS = 30*48
LOCK = 13*SLOT + service.LABEL_AGE
MARGIN = pd.Timedelta(minutes=5)
BACKOFF = (15, 45)
OUTAGE_BACKOFF = (120,)
TRANSIENT = {"ReadTimeout", "ConnectTimeout", "Timeout", "ConnectionError",
             "ChunkedEncodingError", "TemporaryReportError"}
RETRY_REASONS = {"source:"+name for name in TRANSIENT}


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


def report(root, plan, stamp, *, hourly=False):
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
        out["feed"] = feed_audit.summarize(db, plan, stamp)
        if not hourly:
            out["feed"].pop("by_nz_hour")
        else:
            from src.v6 import dayparts

            try:
                out["dayparts"] = dayparts.summarize(db, plan, stamp)
            except (ValueError, TypeError, KeyError, sqlite3.Error):
                out["dayparts"] = {"mode": "unavailable"}
        try:
            out["outage"] = outage.status(root, db, plan, stamp)
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
            out["outage"] = dict(mode="unavailable", trial_credit=0)
        try:
            out["long_gap"] = gap_shadow.status(root, db, plan, stamp, evidence=hourly)
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
            out["long_gap"] = dict(mode="unavailable", error=type(exc).__name__)
        try:
            out["grid_signal"] = grid_signal.status(root, db, plan, stamp)
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
            out["grid_signal"] = dict(mode="unavailable", error=type(exc).__name__)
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


def attempt_window(root, db, plan, due, stopped):
    """Only transient source failures can consume another try in this window."""
    field = due <= plan.last
    reduced = field and transport.reduced_retries(db, due)
    backoff = OUTAGE_BACKOFF if reduced else BACKOFF
    start, tries = due-MARGIN, 0
    again = start
    if field:
        # Attempts survive crashes. Never re-evaluate a completed or blocked issue.
        rows = db.execute("SELECT state,reason,finished FROM attempts WHERE issue=? "
                          "ORDER BY id DESC LIMIT 3", (due.value,)).fetchall()
        tries = len(rows)
        if tries:
            if tries > len(backoff) or any(
                state != "failed" or reason not in RETRY_REASONS
                for state, reason, _ in rows
            ):
                return
            again = pd.Timestamp(rows[0][2], tz="UTC")+pd.Timedelta(seconds=backoff[tries-1])
    elif db.execute("SELECT 1 FROM receipts WHERE seen>=? AND seen<? LIMIT 1",
                    (start.value, due.value)).fetchone():
        return

    def receive(connection):
        remaining = (due-service.now()).total_seconds()
        return collector.ingest(connection, read_timeout=max(1, min(45, remaining-5)),
                                alternate=tries == 1,
                                download=transport.receive(connection, due, tries+1, stopped, stats,
                                                           reduced=reduced))

    while not stopped():
        stamp = service.now()
        if not start <= stamp < due or again >= due:
            return
        if stamp < again:
            time.sleep(min(5., (again-stamp).total_seconds()))
            continue
        stats = {}
        try:
            if field:
                result = service.observe(db, receive, clock=service.now,
                                         expected_issue=due)
                emit(root, "issue_attempt", attempt=tries+1, transport=stats, **result)
                if (result["status"], result.get("reason")) in gap_shadow.REASONS and not stopped():
                    # The primary outcome is already committed. Never retry it for a shadow failure.
                    try:
                        state = gap_shadow.capture(root, db, plan, due, service.now)
                    except Exception as exc:
                        emit(root, "shadow_failed", due_utc=due.isoformat(), error=type(exc).__name__)
                    else:
                        emit(root, "long_gap_shadow", due_utc=due.isoformat(), state=state)
            else:
                info = receive(db)
                emit(root, "follow_up", last_end_utc=info["last_end_utc"], transport=stats)
            return
        except (OSError, ValueError, RuntimeError) as exc:
            error = type(exc).__name__
            emit(root, "failed", due_utc=due.isoformat(), attempt=tries+1, error=error, transport=stats)
            if error not in TRANSIENT or tries >= len(backoff):
                return
            if field and db.execute("SELECT reason FROM attempts WHERE issue=? ORDER BY id DESC LIMIT 1",
                                    (due.value,)).fetchone() != ("source:"+error,):
                return
            again = service.now()+pd.Timedelta(seconds=backoff[tries])
            tries += 1


def collect(root, db, plan, probe):
    stopped = (root/"STOP").exists
    stamp = service.now()
    due = max(plan.first, stamp.floor(SLOT)+SLOT)
    if probe and not stopped() and due-stamp > MARGIN+pd.Timedelta(minutes=1):
        # Startup/recovery check, outside issuance windows. No forecast credit.
        try:
            result = collector.ingest(db, read_timeout=45,
                                      download=transport.receive(db, due, 1, stopped, {}))
            emit(root, "source_probe", last_end_utc=result["last_end_utc"],
                 delay_minutes=result["delay_minutes"])
        except (OSError, ValueError, RuntimeError) as exc:
            emit(root, "probe_failed", error=type(exc).__name__)
            if transport.busy() and not stopped():
                raise TimeoutError("EMI probe stalled") from exc
    for due in windows(plan, service.now, time.sleep, stopped):
        attempt_window(root, db, plan, due, stopped)
        # Opt-in, after both existing decisions and outside the primary retry loop.
        grid_stalled = False
        if due <= plan.last and not stopped():
            try:
                state = grid_signal.capture(root, db, plan, due, service.now)
            except Exception as exc:
                emit(root, "grid_failed", due_utc=due.isoformat(), error=type(exc).__name__)
            else:
                if state:
                    emit(root, "grid_signal", due_utc=due.isoformat(), state=state)
                grid_stalled = state == "source_failed" and transpower.busy()
        # A stuck DNS lookup must not occupy the only download slot for the rest
        # of the study. The pinned watchdog restarts this process between windows.
        if transport.busy() and not stopped():
            emit(root, "download_stalled", due_utc=due.isoformat())
            raise TimeoutError("EMI worker did not exit")
        # The failure is already committed: a restart cannot repeat this issue.
        # Never strand a standalone EMI collector over an optional sensor.
        if (grid_stalled and due < plan.last and not stopped()
                and lock_active(root/"watchdog.writer.sqlite3")):
            emit(root, "grid_download_stalled", due_utc=due.isoformat())
            raise TimeoutError("Grid worker did not exit")
    emit(root, "stopped" if stopped() else "finished")


def run(root, new, *, automatic=False, arm=False):
    db_path = root/"pilot.sqlite3"
    with writer(db_path):
        if new:
            plan = initialise(root, service.now())
        else:
            plan = load_plan(root)
            if automatic and ((root/"STOP").exists() or service.now() >= plan.finish):
                return
            if not db_path.is_file():
                raise FileNotFoundError("Missing trial ledger; restore before resuming")
            if (plan.version,plan.point_version) != (profile.load()[0],weight_version()):
                raise ValueError("Restore the original model versions before resuming")
            if service.now() >= plan.finish:
                raise ValueError("This trial has ended")
        # rw allows SQLite to recover its journal but never creates a new file.
        connection = (service.open_pilot(db_path) if new else
                      sqlite3.connect(db_path.resolve().as_uri()+"?mode=rw", uri=True, timeout=20))
        with closing(connection) as db:
            if not new:
                db.executescript("PRAGMA foreign_keys=ON; PRAGMA recursive_triggers=ON;")
                validate_ledger(db)
                if not automatic:
                    (root/"STOP").unlink(missing_ok=True)
            if arm:
                emit(root, "armed")
                return
            event = "auto_resumed" if automatic else "started" if new else "resumed"
            emit(root, event, pid=os.getpid(), **plan.fields())
            seen = service.receipt(db)
            probe = not seen or seen[0] < (service.now()-SLOT).value
            collect(root, db, plan, probe)


def supervise(root):
    """Scheduler entry: never initialise a missing trial or override a pause."""
    if not (root/"plan.json").is_file():
        raise FileNotFoundError("Missing trial plan")
    try:
        run(root, False, automatic=True)
    except WriterBusy:
        return
    except Exception as exc:
        emit(root, "worker_failed", error=type(exc).__name__)
        raise


def lock_active(path):
    if not path.is_file():
        return False
    with closing(sqlite3.connect(path, timeout=0)) as db:
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            return True
        return False


def status(root, *, hourly=False):
    if not (root/"plan.json").is_file():
        return {"phase":"not_started", "release":"hold"}
    plan = load_plan(root)
    data = report(root, plan, service.now(), hourly=hourly)
    # Read the writer's OS-backed lock, not a PID that might have been reused.
    data["writer_active"] = lock_active(root/"pilot.writer.sqlite3")
    data["watchdog_active"] = lock_active(root/"watchdog.writer.sqlite3")
    data["stop_requested"] = (root/"STOP").exists()
    stamp = utc(data["as_of_utc"])
    due = max(plan.first, stamp.floor(SLOT)+SLOT)
    data["current_or_next_window_utc"] = (due-MARGIN).isoformat() if due <= plan.finish else None
    receipt = data["last_receipt_utc"]
    data["receipt_overdue"] = not receipt or stamp-utc(receipt) > SLOT+MARGIN
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start","status","feed","stop","resume","supervise","arm"])
    parser.add_argument("--root", type=Path, default=ROOT, help="Explicit local trial folder")
    args = parser.parse_args()
    action, root = args.action, args.root.resolve()
    if action == "status":
        print(json.dumps(status(root), indent=2, allow_nan=False))
    elif action == "feed":
        with closing(service.read_pilot(root/"pilot.sqlite3")) as db:
            db.execute("BEGIN")
            print(json.dumps(feed_audit.summarize(db, load_plan(root), service.now()),
                             indent=2, allow_nan=False))
    elif action == "stop":
        load_plan(root)
        (root/"STOP").touch()
        print("Stop requested. No data removed. Check status after the current fetch.")
    elif action == "supervise":
        supervise(root)
    else:
        run(root, new=action == "start", arm=action == "arm")


if __name__ == "__main__":
    main()
