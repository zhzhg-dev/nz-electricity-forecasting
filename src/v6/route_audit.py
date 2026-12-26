"""Input availability at elapsed +6 h targets, not a delivery or accuracy estimate."""
import argparse
from contextlib import closing
import json
from math import isfinite
from pathlib import Path
import sqlite3

import pandas as pd

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT, ZONE
from src.v5 import service
from src.v6 import dayparts, gap_shadow, grid_signal, long_gap, outage, transpower, trial

ROUTES = ("eligible", "gap_supported", "outage_without_grid", "outage_with_grid",
          "outage_unsupported", "unattempted", "other")


def _signals(root, plan, stamp):
    """Count measurements, not activation probes, fit results or later polls."""
    path = root/grid_signal.FILE
    if not path.is_file():
        return set()
    with closing(service.read_pilot(path)) as side:
        side.execute("BEGIN")
        tables = {r[0] for r in side.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"signals", "switches"} <= tables:
            return set()
        changes = grid_signal._settings(side, plan, stamp)
        rows = grid_signal._history(side, stamp)

    signals = set()
    index = 0
    for row in rows:
        issue = utc(row["issue_utc"])
        if not plan.first <= issue <= min(plan.last, stamp) or row["state"] == "source_failed":
            continue
        finished = utc(row["finished_utc"])
        while index < len(changes) and changes[index][0] <= finished.value:
            index += 1
        if not index or not changes[index-1][1] or changes[index-1][0] > (issue-trial.MARGIN).value:
            raise ValueError("unverified_grid_enrollment")
        received, observed = utc(row["received_utc"]), utc(row["observed_utc"])
        if (row["state"] not in ("unmatched", "warming_up", "predicted", "fit_failed")
                or not issue-trial.MARGIN <= received <= finished or not observed <= received
                or received-observed > transpower.AGE_LIMIT
                or not all(isfinite(row[k]) for k in transpower.FIELDS)):
            raise ValueError("invalid_grid_measurement")
        signals.add(issue)
    return signals


def _eligible(db, plan, stop):
    """The actual issued row takes precedence over retries, as in the delivery audit."""
    rows = db.execute(
        "SELECT issue,finished,last_receipt,status,payload FROM outlook "
        "WHERE issue BETWEEN ? AND ? AND status IN (?,?)",
        (plan.first.value, stop.value, *service.ALLOWED))
    eligible = set()
    for key, finished, received, status, payload in rows:
        row = json.loads(payload)
        if (key % SLOT.value or not key-trial.MARGIN.value <= received <= finished <= key
                or utc(row["issue_utc"]).value != key or row["status"] != status
                or row["version"] != plan.version
                or (row.get("point_check") == "available"
                    and row.get("point_version") != plan.point_version)):
            raise ValueError("wrong_profile_record")
        eligible.add(key)
    return eligible


def _route(db, issue, attempt, signals):
    if attempt is None:
        return "unattempted"
    state, reason, finished = attempt
    cutoff = pd.Timestamp(finished, tz="UTC")
    if not issue-trial.MARGIN <= cutoff < issue:
        return "other"
    if (state, reason) in gap_shadow.REASONS:
        return "gap_supported" if gap_shadow.candidate(db, issue, cutoff) else "other"
    if state != "failed" or reason not in trial.RETRY_REASONS:
        return "other"
    # An in-window EMI receipt rules out a pure download outage, even on a failed retry.
    if db.execute("SELECT 1 FROM receipts WHERE seen>=? AND seen<? LIMIT 1",
                  ((issue-trial.MARGIN).value, issue.value)).fetchone():
        return "other"
    if outage.cached(db, issue, cutoff)["state"] != "available":
        return "outage_unsupported"
    return "outage_with_grid" if issue in signals else "outage_without_grid"


def check(root, stamp=None):
    """Partition every elapsed boundary once. Do not inspect labels or saved shadow points."""
    stamp = service.now() if stamp is None else utc(stamp)
    plan = trial.load_plan(root)
    stop = min(stamp.floor(SLOT), plan.last)
    groups = {f"{h:02d}": dict.fromkeys(("scheduled", *ROUTES), 0) for h in dayparts.HOURS}
    signals = _signals(root, plan, stamp)
    # Evaluating hundreds of archived inputs can take seconds. Do not keep a read
    # transaction on the writer's file throughout the model replay.
    with closing(sqlite3.connect(":memory:")) as db:
        with closing(service.read_pilot(root/"pilot.sqlite3")) as source:
            source.backup(db, pages=256, sleep=0.05)
        db.execute("PRAGMA query_only=ON")
        eligible = _eligible(db, plan, stop)
        attempts = {key: row for key, *row in db.execute(
            "SELECT issue,state,reason,finished FROM attempts WHERE issue BETWEEN ? AND ? "
            "AND finished<=? ORDER BY issue,finished,id", (plan.first.value, stop.value, stamp.value))}
        for due in pd.date_range(plan.first, stop, freq=SLOT):
            route = ("eligible" if due.value in eligible else
                     _route(db, due, attempts.get(due.value), signals))
            hour = (due+dayparts.LEAD).tz_convert(ZONE).hour
            band = groups[f"{hour//6*6:02d}"]
            band["scheduled"] += 1
            band[route] += 1

    total = {k: sum(band[k] for band in groups.values()) for k in ("scheduled", *ROUTES)}
    return dict(mode="input_availability", release="hold", trial_credit=0,
                as_of_utc=stamp.isoformat(), timezone=ZONE, lead_hours=6,
                shadow_plan_id=gap_shadow.plan_id(plan), replay_version=long_gap.load()[0],
                total=total, by_target_hour_nz=groups)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.ROOT)
    parser.add_argument("--as-of", type=utc, help="Offset-aware historical cutoff")
    args = parser.parse_args(argv)
    if args.as_of is not None and args.as_of > service.now():
        parser.error("Cutoff must not be in the future")
    print(json.dumps(check(args.root, args.as_of), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
