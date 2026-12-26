"""Read-only paired evidence for long-gap forecasts stored before the issue deadline."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
from math import fsum, isfinite
from pathlib import Path

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT, ZONE
from src.v5 import service
from src.v6 import gap_shadow, grid_model, long_gap, point_audit, trial


def _verify(db, issue, finished, item):
    """Require the original in-window EMI receipt and the decision that enabled capture."""
    target = issue + grid_model.LEAD
    tail = item["tail_slots"]
    if (item["mode"] != "shadow_only" or not item["version"]
            or utc(item["target_start_utc"]) != target
            or type(tail) is not int or not long_gap.LOW <= tail <= long_gap.HIGH
            or utc(item["last_end_utc"]) != issue-tail*SLOT):
        raise ValueError("invalid_gap_record")
    points = [item[k] for k in ("p05", "p50", "p95", "seasonal_mw")]
    if (any(type(p) not in (int, float) or not isfinite(p) or p < 0 for p in points)
            or not points[0] <= points[1] <= points[2]):
        raise ValueError("invalid_gap_points")
    source = gap_shadow.basis(db, issue, finished)
    if not source or source[0] != item["primary_state"]:
        raise ValueError("unmatched_gap_attempt")
    if not item["source_sha256"] or source[1] != (utc(item["received_utc"]).value, item["source_sha256"]):
        raise ValueError("unmatched_gap_receipt")


def _metrics(rows, stamp):
    pending = [lock for _, lock, _, _ in rows if lock > stamp]
    pairs = []
    covered = 0
    widths = []
    for target, _, item, label in rows:
        if label is None:
            continue
        covered += item["p05"] <= label <= item["p95"]
        widths.append(item["p95"]-item["p05"])
        pairs.append((target.date().isoformat(), dict(
            model=abs(item["p50"]-label), seasonal=abs(item["seasonal_mw"]-label))))
    n = len(pairs)
    mature = len(rows)-len(pending)
    result = dict(recorded=len(rows), pending=len(pending), mature=mature, paired=n,
                  missing_locked_label=mature-n, paired_dates=len({day for day, _ in pairs}),
                  next_lock_nz=min(pending).tz_convert(ZONE).isoformat() if pending else None)
    if n:
        result.update(mae_mw=fsum(p["model"] for _, p in pairs)/n,
                      seasonal_mae_mw=fsum(p["seasonal"] for _, p in pairs)/n,
                      model_minus_seasonal=point_audit._contrast(pairs, "model", "seasonal"),
                      covered=covered, coverage=covered/n, mean_width_mw=fsum(widths)/n)
    return result


def summarize(db, records, stamp):
    """Use the same half-hours for both errors. Never score a hypothetical replay."""
    stamp = utc(stamp)
    groups = defaultdict(list)
    seen = set()
    for finished, item in records:
        if finished > stamp:
            continue
        issue = utc(item["issue_utc"])
        if issue in seen:
            raise ValueError("duplicate_gap_issue")
        seen.add(issue)
        _verify(db, issue, finished, item)
        target = (issue+grid_model.LEAD).tz_convert(ZONE)
        label = grid_model.label(db, issue, stamp)
        groups[item["version"]].append((target, issue+gap_shadow.LOCK, item, label))
    versions = {}
    for version, rows in groups.items():
        bands = {f"{h:02d}": _metrics([r for r in rows if h <= r[0].hour < h+6], stamp)
                 for h in range(0, 24, 6)}
        versions[version] = dict(total=_metrics(rows, stamp), by_target_hour_nz=bands)
    return dict(mode="stored_shadow_only", trial_credit=0, release="hold",
                as_of_utc=stamp.isoformat(), timezone=ZONE, lead_hours=grid_model.LEAD.total_seconds()/3600,
                recorded=sum(len(rows) for rows in groups.values()), by_version=versions)


def check(root, stamp=None):
    stamp = service.now() if stamp is None else utc(stamp)
    plan = trial.load_plan(root)
    records = list(gap_shadow.stored(root, plan, stamp))
    with closing(service.read_pilot(root/"pilot.sqlite3")) as db:
        db.execute("BEGIN")
        return summarize(db, records, stamp)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.ROOT)
    parser.add_argument("--as-of", type=utc, help="Offset-aware cutoff, e.g. 2026-12-26T21:30+13:00")
    args = parser.parse_args(argv)
    if args.as_of is not None and args.as_of > service.now():
        parser.error("Cutoff must not be in the future")
    print(json.dumps(check(args.root, args.as_of), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
