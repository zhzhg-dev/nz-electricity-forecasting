"""Prospective issuances and as-of evaluation; these do not overwrite the replay."""
import json
import math

import pandas as pd

from src.ingestion.vintages import as_of, utc
from src.models.demand_v2 import SLOT, HORIZON_STEPS, boundary
from src.models.registry import HISTORY, predict


def now():
    return pd.Timestamp.now(tz="UTC")


def _watermark(db, cutoff):
    return db.execute("SELECT max(seen) FROM receipts WHERE seen<=?", (cutoff.value,)).fetchone()[0]


def validate(rows):
    if [r["horizon_hours"] for r in rows] != [h / 2 for h in HORIZON_STEPS]:
        raise ValueError("Require exactly four ordered leads")
    for row in rows:
        for name in ("baseline_mw", "tree_mw", "blend_mw", "served_mw"):
            v = row.get(name)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError("Invalid forecast")


def issue_next(db, key, bundle, clock=now, *, scheduled=None, shadow=False):
    cutoff = utc(clock())
    issue = cutoff.ceil(SLOT)
    if scheduled is not None and issue != utc(scheduled):
        raise ValueError("Missed boundary; never backfill")
    grid = pd.date_range(end=issue - SLOT, periods=HISTORY, freq=SLOT)
    receipt = _watermark(db, cutoff)
    loads = as_of(db, cutoff).reindex(grid)
    # Capture the request before either model runs. The candidate never selects served_mw.
    if shadow:
        from src.shadow import input_digest, run_shadow
        snapshot = input_digest(loads, cutoff)
    predictions = predict(bundle, loads.copy(), delayed=True)
    delayed = pd.isna(loads.iloc[-1])
    for row in predictions:
        row.update(input_cutoff_utc=cutoff.isoformat(), missing_inputs=int(loads.isna().sum()),
                   policy="seasonal_fallback" if delayed else "blend",
                   served_mw=row["baseline_mw" if delayed else "blend_mw"])
        if shadow:
            row["shadow_input_sha256"] = snapshot
    validate(predictions)
    latest = loads.last_valid_index() + SLOT
    payload = json.dumps(predictions, allow_nan=False)
    with db:
        db.execute("BEGIN IMMEDIATE")
        # Catch a concurrent receipt committed during inference. After issuance,
        # record() refuses receipts at or before created, making replay stable.
        if receipt != _watermark(db, cutoff):
            raise ValueError("Input vintage changed during inference")
        created = utc(clock())
        if created < cutoff or created > issue:
            raise ValueError("Missed boundary; never backfill")
        cursor = db.execute("INSERT OR IGNORE INTO issued_v1 VALUES (?,?,?,?,?)",
                            (issue.value, created.value, latest.value, key, payload))
        if not cursor.rowcount:
            key, payload = db.execute("SELECT version,predictions FROM issued_v1 WHERE issue=?",
                                      (issue.value,)).fetchone()
            return dict(issue_utc=issue.isoformat(), inserted=False, version=key,
                        missing_inputs=json.loads(payload)[0].get("missing_inputs"))
    result = dict(issue_utc=issue.isoformat(), inserted=True,
                  missing_inputs=int(loads.isna().sum()), version=key)
    # Commit v1 first. Never recompute a proposal after a retry or partial run.
    if shadow:
        result["shadow"] = run_shadow(db, issue, created, loads, snapshot, clock)
    return result


def forecasts(db, when, *, first_issue=None, last_issue=None):
    when = utc(when)
    records = []
    first = utc(first_issue).value if first_issue is not None else pd.Timestamp.min.value
    last = utc(last_issue).value if last_issue is not None else pd.Timestamp.max.value
    for issue_ns, created_ns, latest_ns, version, data in db.execute(
            "SELECT * FROM issued_v1 WHERE created<=? AND issue BETWEEN ? AND ? ORDER BY issue",
            (when.value, first, last)):
        issue, created, latest = [pd.Timestamp(n, tz="UTC") for n in (issue_ns, created_ns, latest_ns)]
        if issue.floor(SLOT) != issue or not latest <= created <= issue or issue - created > SLOT:
            raise ValueError("Inconsistent forecast clock")
        rows = json.loads(data)
        validate(rows)
        for row in rows:
            target = utc(row["target_start_utc"])
            if not latest <= utc(row["input_cutoff_utc"]) <= created:
                raise ValueError("Invalid input vintage")
            field = {"blend": "blend_mw", "seasonal_fallback": "baseline_mw"}.get(row["policy"])
            if not field or row["served_mw"] != row[field]:
                raise ValueError("Unknown or inconsistent serving policy")
            if target != issue + pd.Timedelta(hours=row["horizon_hours"]):
                raise ValueError("Incorrect forecast horizon")
            records.append({**row, "target_start_utc": target, "issue_utc": issue, "created_utc": created,
                            "delay_minutes": (issue - latest).total_seconds() / 60, "version": version})
    return pd.DataFrame(records)


def score_winter(db, when, year=2027):
    start, stop = boundary(f"{year}-06-01"), boundary(f"{year}-09-01")
    if utc(when) < stop:
        raise ValueError("Winter is not complete")
    grid = pd.date_range(start, stop, freq=SLOT, inclusive="left")
    actual = as_of(db, when).reindex(grid)
    frame = forecasts(db, when)
    if frame.empty or actual.isna().any():
        raise ValueError("Missing forecasts or observations")
    frame = frame[frame.target_start_utc.isin(grid)]
    if frame.version.nunique() != 1:
        raise ValueError("Require one locked model version")
    output = []
    for h in HORIZON_STEPS:
        part = frame[frame.horizon_hours == h / 2].set_index("target_start_utc")
        if not part.index.equals(grid):
            raise ValueError("Incomplete winter forecast grid")
        output.append(dict(horizon_hours=h / 2, n=len(grid), version=part.version.iloc[0],
                           median_delay_min=part.delay_minutes.median(),
                           **{m + "_mae": (part[m + "_mw"] - actual).abs().mean()
                              for m in ("baseline", "tree", "blend", "served")}))
    return pd.DataFrame(output)
