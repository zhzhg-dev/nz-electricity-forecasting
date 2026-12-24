"""Private, read-only scores for the closing half-hour and six-hour corrections."""
from collections import defaultdict
from math import isfinite

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT, ZONE
from src.v5 import service
from src.v6 import gap_shadow, grid_model


def label(db, issue, stamp):
    """UNI for [issue−30min, issue), frozen exactly seven days after issue."""
    issue = grid_model._issue(issue)
    lock = issue+service.LABEL_AGE
    if utc(stamp) < lock:
        return None
    row = db.execute("SELECT mw FROM events WHERE slot=? AND seen BETWEEN ? AND ? "
                     "ORDER BY seen DESC LIMIT 1",
                     ((issue-SLOT).value, issue.value, lock.value)).fetchone()
    # A null revision retracts the reading; do not search back for a non-null one.
    if row is None or row[0] is None:
        return None
    mw = float(row[0])
    if not isfinite(mw) or mw < 0:
        raise ValueError("invalid_nowcast_label")
    return mw


def _metrics(cases, stamp, delay):
    paired = [(issue, y, points) for issue, y, points in cases if y is not None]
    stats = dict(eligible=len(cases), mature=sum(t+delay <= stamp for t, _, _ in cases),
                 paired=len(paired), dates=len({t.tz_convert(ZONE).date() for t, _, _ in paired}))
    if not paired:
        return stats
    for name in paired[0][2]:
        errors = [abs(y-points[name]) for _, y, points in paired]
        stats[name+"_mae_mw"] = sum(errors)/len(paired)
    if "augmented_mae_mw" in stats:
        stats["paired_delta_mw"] = stats["augmented_mae_mw"]-stats["control_mae_mw"]
    return stats


def summarize(db, rows, stamp):
    """Score only stored estimates. Old rows and failed estimates never earn credit."""
    stamp = utc(stamp)
    baseline, corrected, future = defaultdict(list), defaultdict(list), defaultdict(list)
    absent = unavailable = 0
    for row in rows:
        if utc(row["finished_utc"]) > stamp:
            continue
        item = row.get("nowcast")
        if item is None:
            absent += 1
            continue
        if item["state"] == "unavailable":
            unavailable += 1
            continue
        issue = grid_model._issue(row["issue_utc"])
        if utc(row["finished_utc"]) >= issue or item["state"] not in ("predicted", "warming_up"):
            raise ValueError("invalid_nowcast_record")
        key = f"{item['model_id']}:{item['version']}"
        actual = label(db, issue, stamp)
        points = dict(seasonal=item["seasonal_mw"], prior=item["prior_mw"])
        baseline[key].append((issue, actual, points))
        if item["state"] != "predicted":
            continue
        corrected[key].append((issue, actual, dict(**points, control=item["control_mw"],
                                                  augmented=item["augmented_mw"])))
        if "version" in row and "p50" in row:
            six = dict(long_gap=row["p50"], control=item["control_6h_mw"],
                       augmented=item["augmented_6h_mw"])
            future[f"{key}:{row['version']}"].append((issue, grid_model.label(db, issue, stamp), six))

    return dict(mode="shadow_only", absent=absent, unavailable=unavailable,
                by_version={key: dict(baseline=_metrics(base, stamp, service.LABEL_AGE),
                                      corrected=_metrics(corrected[key], stamp, service.LABEL_AGE))
                            for key, base in baseline.items()},
                by_gap_version={key: _metrics(group, stamp, gap_shadow.LOCK)
                                for key, group in future.items()})
