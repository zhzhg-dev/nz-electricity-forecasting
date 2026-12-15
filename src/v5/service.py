"""A separately measurable, opt-in pilot; no writes to the V1/V4 store."""
import json
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.runtime.state import database
from src.ingestion.vintages import as_of, connect, utc
from src.models.demand_v2 import SLOT
from src.shadow import input_digest, LABEL_AGE
from src.v5.profile import forecast, request_window, PEAK

DATABASE = database()
ALLOWED = ("ready", "delayed")


def now():
    return pd.Timestamp(datetime.now(timezone.utc))


def open_pilot(path=None):
    path = DATABASE if path is None else path
    db = connect(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS outlook(
            issue INTEGER PRIMARY KEY, finished INTEGER NOT NULL CHECK(finished<=issue),
            last_receipt INTEGER NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS attempts(
            id INTEGER PRIMARY KEY, issue INTEGER NOT NULL, finished INTEGER NOT NULL,
            state TEXT NOT NULL, reason TEXT NOT NULL);
    """)
    for table in ("outlook", "attempts"):
        for op in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS stop_{op}_{table} BEFORE {op} ON {table}
                           BEGIN SELECT RAISE(ABORT,'Immutable pilot'); END""")
    return db


def read_pilot(path=None):
    path = DATABASE if path is None else path
    return sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True, timeout=5)


def receipt(db):
    return db.execute("SELECT seen, hash FROM receipts ORDER BY seen DESC LIMIT 1").fetchone()


def advisory(loads, cutoff):
    result = forecast(loads, cutoff)
    if not result["forecasts"]:
        return result
    # Compare against the incumbent seasonal fallback only when the final slot is absent.
    for row in result["forecasts"]:
        h = int(2*row["horizon_hours"])
        row["seasonal_mw"] = float(np.nanmedian([loads.iloc[h-w*336] for w in range(1,5)]))
    result["point_check"] = "not_supported"
    if result["tail_slots"] <= 7:
        try:
            from src.v5.nhits import predict_points, weight_version
            points = predict_points(loads)
            result["point_version"] = weight_version()
            if set(points) != {.5, 1., 6., 24.} or not all(np.isfinite(v) and v>=0 for v in points.values()):
                raise ValueError("invalid_points")
            for row in result["forecasts"]:
                h = row["horizon_hours"]
                if h in points:
                    row["nhits_mw"] = float(points[h])
            result["point_check"] = "available"
        except (ImportError, OSError, ValueError, KeyError):
            result["point_check"] = "unavailable"
    return result


def observe(db, fetch, clock=now, *, expected_issue=None):
    """One boundary, at most one issuance. Failed attempts remain visible on retry."""
    started = utc(clock())
    issue = started.ceil(SLOT)
    if expected_issue is not None and (issue != utc(expected_issue) or started >= issue):
        return dict(issue_utc=utc(expected_issue).isoformat(), status="missed", reason="woke_late")
    key = issue.value

    def note(state, reason, finished):
        db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES (?,?,?,?)",
                   (key, finished.value, state, reason))
        return dict(issue_utc=issue.isoformat(), status=state, reason=reason)

    if db.execute("SELECT 1 FROM outlook WHERE issue=?", (key,)).fetchone():
        return {"issue_utc": issue.isoformat(), "status":"duplicate"}
    stage = "source"
    try:
        fetch(db)
        cutoff = utc(clock())
        watermark = receipt(db)
        if not watermark or not started.value <= watermark[0] <= cutoff.value:
            raise ValueError("no_current_receipt")
        if cutoff >= issue:
            with db:
                return note("missed", "source_deadline", cutoff)
        stage = "inference"
        loads = request_window(as_of(db, cutoff), cutoff)
        result = advisory(loads, cutoff)
        result.update(input_sha256=input_digest(loads, cutoff), source_sha256=watermark[1],
                      received_utc=pd.Timestamp(watermark[0], tz="UTC").isoformat())
        payload = json.dumps(result, allow_nan=False)
    except Exception as error:
        # Preserve an audit entry without the contents of URLs, request bodies or secrets.
        with db:
            note("failed", stage+":"+type(error).__name__, utc(clock()))
        raise
    with db:
        db.execute("BEGIN IMMEDIATE")
        finished = utc(clock())
        if finished < cutoff or finished > issue:
            return note("missed", "forecast_deadline", finished)
        if receipt(db) != watermark:
            return note("failed", "source_changed", finished)
        if result["status"] == "blocked":
            return note("blocked", result["reason"], finished)
        cursor = db.execute("INSERT OR IGNORE INTO outlook VALUES(?,?,?,?,?)",
                            (key, finished.value, watermark[0], result["status"], payload))
        if not cursor.rowcount:
            return note("duplicate", "already_issued", finished)
        return {**note(result["status"], result["reason"], finished),
                "tail_slots":result["tail_slots"], "point_check":result["point_check"]}


def latest(db, when):
    """Serve only until the next delivery deadline. Never carry an expired run forward."""
    when = utc(when)
    row = db.execute("SELECT finished,payload FROM outlook WHERE finished<=? AND issue>? "
                     "ORDER BY issue DESC LIMIT 1", (when.value, (when-SLOT).value)).fetchone()
    if not row:
        return None
    return dict(json.loads(row[1]), finished_utc=pd.Timestamp(row[0], tz="UTC").isoformat())


def status(db, when, days=30):
    when = utc(when)
    if not 1 <= days <= 365:
        raise ValueError("Report range must be 1–365 days")
    stop = when.floor(SLOT)
    global_first = db.execute("SELECT min(issue) FROM attempts WHERE finished<=?", (when.value,)).fetchone()[0]
    if global_first is None:
        return dict(state="not_started", scheduled=0, release="hold")
    first = pd.Timestamp(global_first, tz="UTC")
    window_size = pd.Timedelta(days=days)
    start = max(first, stop-window_size+SLOT)
    grid = pd.date_range(start, stop, freq=SLOT)
    window = (start.value, stop.value, when.value)
    counts = dict(db.execute("SELECT state,count(*) FROM attempts WHERE issue BETWEEN ? AND ? "
                             "AND finished<=? GROUP BY state",window))
    eligible = db.execute("SELECT count(*) FROM outlook WHERE issue BETWEEN ? AND ? "
                          "AND finished<=? AND status IN (?,?)", (*window,*ALLOWED)).fetchone()[0]
    # Two independent windows: 30 delivery days and the last 30 fully observable
    # scoring days. Never drop failures from the denominator of either window.
    mature_stop = (when - 13*SLOT - LABEL_AGE).floor(SLOT)
    mature = pd.date_range(max(first, mature_stop-window_size+SLOT), mature_stop, freq=SLOT)
    latest_run = latest(db, when)
    last_receipt = db.execute("SELECT max(seen) FROM receipts WHERE seen<=?", (when.value,)).fetchone()[0]
    if latest_run:
        state = latest_run["status"]
    else:
        state = "no_current_forecast"
    flags = []
    if not latest_run:
        flags.append("No unexpired pilot. Check the collector and source.")
    elif state == "review":
        flags.append("Long input delay. Do not use without manual review.")
    if not last_receipt or when.value-last_receipt > (SLOT+pd.Timedelta(minutes=5)).value:
        flags.append("Source heartbeat overdue.")
    out = dict(state=state, release="hold", as_of_utc=when.isoformat(), scheduled=len(grid),
               eligible=eligible, attempts=counts, alerts=flags,
               on_time=eligible/len(grid) if len(grid) else None,
               first_due_utc=start.isoformat() if len(grid) else None,
               last_due_utc=stop.isoformat() if len(grid) else None,
               first_mature_issue_utc=mature[0].isoformat() if len(mature) else None,
               last_mature_issue_utc=mature_stop.isoformat() if len(mature) else None,
               current={k:latest_run[k] for k in ("issue_utc", "last_end_utc", "planned_slots",
                         "late_slots", "tail_slots","reading_age_min")} if latest_run else None,
               matured=len(mature), paired=0)
    if len(mature):
        out.update(score(db, mature))
    return out


def score(db, mature):
    """6-hour pilot check: arrivals beyond target end + 7 days cannot rescue missing labels."""
    grouped = {}
    paired = 0
    rows = db.execute("SELECT issue,payload FROM outlook WHERE issue BETWEEN ? AND ? "
                      "AND status IN (?,?) ORDER BY issue",
                      (mature[0].value, mature[-1].value, *ALLOWED))
    for stamp, raw in rows:
        t = pd.Timestamp(stamp, tz="UTC")
        target = t+12*SLOT
        label = db.execute("SELECT mw FROM events WHERE slot=? AND seen<=? "
                           "ORDER BY seen DESC LIMIT 1",
                           (target.value, (target+SLOT+LABEL_AGE).value)).fetchone()
        if not label or label[0] is None:
            continue
        payload = json.loads(raw)
        row = payload["forecasts"][12]
        if utc(row["target_start_utc"]) != target:
            raise ValueError("target_mismatch")
        key = (payload["version"],payload["tail_slots"])
        grouped.setdefault(key, []).append(dict(row, actual=label[0]))
        paired += 1
    summaries = []
    for (version, tail), rows in grouped.items():
        f = pd.DataFrame(rows)
        high = f.actual >= PEAK
        hit = f.actual.between(f.p05, f.p95)
        warning = f.risk >= .20
        fp, fn = int((warning & ~high).sum()), int((~warning & high).sum())
        seasonal = f.seasonal_mw >= PEAK
        summaries.append(dict(version=version, tail_slots=tail, n=len(f),
                              median_mae_mw=float((f.actual-f.p50).abs().mean()),
                              seasonal_mae_mw=float((f.actual-f.seasonal_mw).abs().mean()),
                              brier=float(((f.risk-high.astype(float))**2).mean()),
                              warning_threshold=.20, false_periods=fp, missed_periods=fn,
                              warning_loss_4_to_1=fp+4*fn,
                              seasonal_loss_4_to_1=int((seasonal & ~high).sum()+4*(~seasonal & high).sum()),
                              coverage=float(hit.mean()), high_n=int(high.sum()),
                              high_coverage=float(hit[high].mean()) if high.any() else None))
    return dict(paired=paired, paired_fraction=paired/len(mature), by_version=summaries)
