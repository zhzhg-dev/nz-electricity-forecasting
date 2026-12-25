"""Opt-in, plan-bound Transpower measurement and paired residual forecasts."""
import argparse
from contextlib import closing
import json
import sqlite3

import pandas as pd

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT, ZONE
from src.v5 import service
from src.v6 import gap_shadow, grid_evidence, grid_model, now_live, now_score, transpower
from src.v6 import outage_sensor

FILE = "grid-signal.sqlite3"
RESERVE = pd.Timedelta(seconds=25)


def _encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True)


def _settings(side, plan, stamp):
    changes = side.execute("SELECT at,enabled,plan,probe FROM switches WHERE at<=? ORDER BY at,id",
                           (stamp.value,)).fetchall()
    expected = gap_shadow.plan_id(plan)
    if any(row[2] != expected for row in changes):
        raise ValueError("wrong_grid_plan")
    return changes


def configure(root, plan, enabled, clock):
    """The initial connectivity check is not a scheduled or trainable observation."""
    path = root/FILE
    if not enabled and not path.is_file():
        return "off"
    if enabled and (not (root/"pilot.sqlite3").is_file() or clock() >= plan.last):
        raise ValueError("need_active_trial")
    if path.is_file():
        with closing(service.read_pilot(path)) as side:
            changes = _settings(side, plan, clock())
            if changes and bool(changes[-1][1]) == enabled:
                return "on" if enabled else "off"
    probe = transpower.bounded_fetch(clock) if enabled else None
    with closing(sqlite3.connect(path, timeout=3)) as side:
        side.executescript("""
            CREATE TABLE IF NOT EXISTS switches (
                id INTEGER PRIMARY KEY, at INTEGER NOT NULL, enabled INTEGER NOT NULL,
                plan TEXT NOT NULL, probe TEXT);
            CREATE TABLE IF NOT EXISTS signals (
                issue INTEGER PRIMARY KEY, finished INTEGER NOT NULL CHECK(finished<issue),
                payload TEXT NOT NULL);
        """)
        for table in ("switches", "signals"):
            for op in ("UPDATE", "DELETE"):
                side.execute(f"""CREATE TRIGGER IF NOT EXISTS stop_{table}_{op} BEFORE {op} ON {table}
                                 BEGIN SELECT RAISE(ABORT,'Immutable grid history'); END""")
        with side:
            side.execute("BEGIN IMMEDIATE")
            now = clock()
            _settings(side, plan, now)
            if enabled and now >= plan.last:
                raise ValueError("field_ended")
            side.execute("INSERT INTO switches(at,enabled,plan,probe) VALUES(?,?,?,?)",
                         (now.value, int(enabled), gap_shadow.plan_id(plan), _encode(probe) if probe else None))
    return "on" if enabled else "off"


def _matched(root, plan, due, received):
    path = root/gap_shadow.FILE
    if not path.is_file():
        return None
    with closing(service.read_pilot(path)) as side:
        row = side.execute("SELECT finished,payload FROM estimates WHERE issue=? AND finished<=?",
                           (due.value, received.value)).fetchone()
    if row is None:
        return None
    return _match_fields(plan, due, received, row)


def _match_fields(plan, due, received, row):
    from src.v6.trial import MARGIN

    item = json.loads(row[1])
    if (item["plan_sha256"] != gap_shadow.plan_id(plan) or utc(item["issue_utc"]) != due
            or utc(item["target_start_utc"]) != due+12*SLOT or item["mode"] != "shadow_only"
            or not (due-MARGIN).value <= utc(item["received_utc"]).value <= row[0] <= received.value < due.value):
        raise ValueError("invalid_grid_match")
    return {k: item[k] for k in ("version", "tail_slots", "p50", "input_sha256", "target_start_utc")}


def _history(side, stamp):
    from src.v6.trial import MARGIN

    rows = []
    for issue, finished, raw in side.execute(
            "SELECT issue,finished,payload FROM signals WHERE finished<=? ORDER BY issue", (stamp.value,)):
        row = json.loads(raw)
        if (grid_model._issue(row["issue_utc"]).value != issue
                or utc(row["finished_utc"]).value != finished
                or not issue-MARGIN.value <= finished < issue):
            raise ValueError("invalid_grid_record_time")
        rows.append(row)
    return rows


def verify_matches(root, plan, rows):
    """Refuse cross-ledger drift, e.g. a partial restore of an older sidecar."""
    matched = [r for r in rows if "version" in r]
    if not matched:
        return
    if not (root/gap_shadow.FILE).is_file():
        raise ValueError("missing_long_gap_match")
    with closing(service.read_pilot(root/gap_shadow.FILE)) as side:
        side.execute("BEGIN")
        for row in matched:
            issue = grid_model._issue(row["issue_utc"])
            stored = side.execute("SELECT finished,payload FROM estimates WHERE issue=?",
                                  (issue.value,)).fetchone()
            if stored is None or not plan.first <= issue <= plan.last:
                raise ValueError("missing_long_gap_match")
            expected = _match_fields(plan, issue, utc(row["received_utc"]), stored)
            if any(row.get(k) != v for k, v in expected.items()):
                raise ValueError("changed_long_gap_match")


def _active(side, plan, due, now):
    from src.v6.trial import MARGIN

    changes = _settings(side, plan, now)
    return (changes and changes[-1][1] and changes[-1][0] <= (due-MARGIN).value
            and not side.execute("SELECT 1 FROM signals WHERE issue=?", (due.value,)).fetchone())


def capture(root, db, plan, due, clock):
    """Call after both primary and long-gap decisions. Never retry an EMI request."""
    from src.v6.trial import MARGIN

    path = root/FILE
    stopped = (root/"STOP").exists
    if not path.is_file() or stopped() or not plan.first <= due <= plan.last:
        return None
    start = clock()
    if due.floor(SLOT) != due or not due-MARGIN <= start <= due-RESERVE:
        return None
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=rw", uri=True, timeout=1)) as side:
        if not _active(side, plan, due, start):
            return None
        item = dict(issue_utc=due.isoformat(), state="source_failed")
        earliest = start
        try:
            signal = transpower.bounded_fetch(clock)
            received = utc(signal["received_utc"])
            if not start <= received < due:
                return "missed"
            earliest = received
        except (OSError, ValueError, RuntimeError) as exc:
            item["error"] = type(exc).__name__
            if type(exc) is ValueError and str(exc).startswith("zone_"):
                item["error"] = str(exc)
        else:
            item.update(signal, state="unmatched")
            match = _matched(root, plan, due, received)
            prior = _history(side, start)
            if match is not None:
                item.update(match)
                try:
                    item.update(grid_model.fit_pair(db, prior, item, received))
                except Exception as exc:
                    # The receipt and the other arm are still useful. Failed
                    # fits never become training examples for the direct model.
                    item.update(state="fit_failed", model_id=grid_model.MODEL_ID,
                                error=type(exc).__name__)
            # Preserve the original match even if an optional estimator is missing.
            if clock() < due-pd.Timedelta(seconds=5):
                try:
                    item["nowcast"] = now_live.estimate(db, prior, item)
                except Exception as exc:
                    item["nowcast"] = dict(state="unavailable", reason=type(exc).__name__)
            else:
                item["nowcast"] = dict(state="unavailable", reason="insufficient_time")
            # Nested only: never promote an outage to a long-gap match or a training row.
            if match is None and not stopped() and clock() < due-pd.Timedelta(seconds=5):
                try:
                    cached = outage_sensor.estimate(db, plan, item)
                    if cached is not None:
                        item["outage_6h"] = cached
                except Exception as exc:
                    item["outage_6h"] = dict(state="withheld", reason=type(exc).__name__)

        with side:
            side.execute("BEGIN IMMEDIATE")
            now = clock()
            if stopped() or now < earliest or now >= due or not _active(side, plan, due, now):
                return "missed"
            item["finished_utc"] = now.isoformat()
            side.execute("INSERT INTO signals VALUES(?,?,?)", (due.value, now.value, _encode(item)))
        return item["state"]


def _metrics(db, rows, stamp):
    predicted = [r for r in rows if r["state"] == "predicted"]
    errors, days = [], set()
    mature = 0
    for row in predicted:
        issue = utc(row["issue_utc"])
        if issue+gap_shadow.LOCK > stamp:
            continue
        mature += 1
        actual = grid_model.label(db, issue, stamp)
        if actual is None:
            continue
        days.add(issue.tz_convert(ZONE).date())
        errors.append([abs(actual-row[k]) for k in ("p50", "control_mw", "augmented_mw")])
    stats = dict(predicted=len(predicted), mature=mature, paired=len(errors), dates=len(days))
    if errors:
        base, control, grid = [sum(col)/len(col) for col in zip(*errors)]
        stats.update(long_gap_mae_mw=base, control_mae_mw=control,
                     augmented_mae_mw=grid, paired_delta_mw=grid-control)
    return stats


def status(root, db, plan, stamp):
    from src.v6.trial import MARGIN

    if not (root/FILE).is_file():
        return {"mode": "off"}
    with closing(service.read_pilot(root/FILE)) as side:
        side.execute("BEGIN")
        changes = _settings(side, plan, stamp)
        if not changes:
            return {"mode": "off"}
        rows = _history(side, stamp)
    verify_matches(root, plan, rows)
    evidence = grid_evidence.summarize(db, rows, stamp)
    # Count an elapsed boundary if monitoring was on when its five-minute window opened.
    index, scheduled = 0, 0
    for due in pd.date_range(plan.first, min(stamp.floor(SLOT), plan.last), freq=SLOT):
        while index < len(changes) and changes[index][0] <= (due-MARGIN).value:
            index += 1
        scheduled += changes[index-1][1] if index else 0
    elapsed = sum(utc(row["issue_utc"]) <= stamp for row in rows)
    valid = [r for r in rows if r["state"] != "source_failed"]
    matched = [r for r in valid if "version" in r]
    scores = {}
    for version, model_id in {(r["version"], r["model_id"]) for r in matched}:
        group = [r for r in matched if r["version"] == version and r["model_id"] == model_id]
        scores[f"{model_id}:{version}"] = _metrics(db, group, stamp)
    probe = json.loads(changes[-1][3]) if changes[-1][3] else None
    try:
        current = now_score.summarize(db, rows, stamp)
    except Exception as exc:
        current = dict(mode="unavailable", reason=type(exc).__name__)
    try:
        outages = outage_sensor.summarize(db, plan, rows, stamp)
    except (ValueError, TypeError, KeyError, sqlite3.Error) as exc:
        outages = dict(mode="unavailable", reason=type(exc).__name__)
    return dict(mode="shadow_only" if changes[-1][1] else "off", outage_6h=outages,
                nowcast=current, evidence=evidence,
                scheduled=scheduled, missed=scheduled-elapsed,
                windows=len(rows), accepted=len(valid), matched=len(matched),
                failed=len(rows)-len(valid), by_version=scores,
                min_pairs=grid_model.MIN_PAIRS, min_days=grid_model.MIN_DAYS,
                latest=rows[-1] if rows else None, last_match=matched[-1] if matched else None,
                activation_probe=probe)


def main():
    from src.v6 import trial

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["enable", "disable", "status", "probe", "evidence", "outages"])
    args = parser.parse_args()
    if args.action == "probe":
        result = transpower.bounded_fetch(service.now)
    else:
        root = trial.ROOT
        plan = trial.load_plan(root)
        if args.action in ("enable", "disable"):
            configure(root, plan, args.action == "enable", service.now)
        with closing(service.read_pilot(root/"pilot.sqlite3")) as db:
            db.execute("BEGIN")
            result = status(root, db, plan, service.now())
            if args.action == "evidence":
                result = result.get("evidence", {"mode": "off"})
            elif args.action == "outages":
                result = result.get("outage_6h", {"mode": "off"})
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
