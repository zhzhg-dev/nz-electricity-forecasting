"""Compare frozen V5, N-HiTS and seasonal +6 h points on the same locked UNI targets."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
from math import fsum, isfinite
from pathlib import Path

import pandas as pd

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT, ZONE
from src.v5 import service
from src.v6 import grid_evidence, grid_model, trial


def _contrast(pairs, left, right):
    """Negative favours the first point. Omit entire NZ target dates, not individual slots."""
    days = defaultdict(list)
    for date, errors in pairs:
        days[date].append(errors[left]-errors[right])
    deltas = [d for values in days.values() for d in values]
    totals = {day: fsum(values) for day, values in days.items()}
    total, n = fsum(totals.values()), len(pairs)
    omitted = {day: (total-value)/(n-len(days[day])) for day, value in totals.items()
               if len(days) > 1}
    return dict(delta_mw=total/n, wins=sum(d < 0 for d in deltas),
                losses=sum(d > 0 for d in deltas), ties=deltas.count(0),
                omit_date_delta_mw=omitted, **grid_evidence._contrast(days))


def _points(item, plan, issue, status):
    if (item["version"] != plan.version or utc(item["issue_utc"]) != issue
            or item["status"] != status or item["region"] != "UNI" or item["unit"] != "MW"):
        raise ValueError("wrong_profile_record")
    if item.get("point_check") != "available":
        return None
    if item.get("point_version") != plan.point_version:
        raise ValueError("wrong_point_version")
    row = item["forecasts"][12]
    target = issue+grid_model.LEAD
    if (row["horizon_hours"] != 6 or utc(row["target_start_utc"]) != target
            or utc(row["target_end_utc"]) != target+SLOT):
        raise ValueError("wrong_point_target")
    points = dict(v5=row["p50"], nhits=row["nhits_mw"], seasonal=row["seasonal_mw"])
    if any(type(v) not in (float, int) or not isfinite(v) or v < 0 for v in points.values()):
        raise ValueError("invalid_point")
    return points


def summarize(db, plan, stamp):
    """Use only eligible stored points. Missing N-HiTS is not an invitation to refit."""
    stamp = utc(stamp)
    end = min((stamp-trial.LOCK).floor(SLOT), plan.last)
    matured = max(0, (end-plan.first)//SLOT+1)
    eligible = no_point = missing_label = 0
    pairs = []
    rows = db.execute("SELECT issue,status,payload FROM outlook WHERE issue BETWEEN ? AND ? "
                      "AND status IN (?,?) ORDER BY issue",
                      (plan.first.value, end.value, *service.ALLOWED))
    for key, status, raw in rows:
        eligible += 1
        issue = grid_model._issue(pd.Timestamp(key, tz="UTC"))
        points = _points(json.loads(raw), plan, issue, status)
        if points is None:
            no_point += 1
            continue
        y = grid_model.label(db, issue, stamp)
        if y is None:
            missing_label += 1
            continue
        date = (issue+grid_model.LEAD).tz_convert(ZONE).date().isoformat()
        pairs.append((date, {k: abs(v-y) for k, v in points.items()}))

    result = dict(mode="diagnostic_only", trial_credit=0, release="hold",
                  as_of_utc=stamp.isoformat(), version=plan.version, point_version=plan.point_version,
                  matured=matured, eligible=eligible, no_point=no_point, missing_label=missing_label,
                  paired=len(pairs), target_dates=len({d for d, _ in pairs}))
    if pairs:
        result["mae_mw"] = {k: fsum(e[k] for _, e in pairs)/len(pairs) for k in pairs[0][1]}
        result["nhits_minus_v5"] = _contrast(pairs, "nhits", "v5")
        result["v5_minus_seasonal"] = _contrast(pairs, "v5", "seasonal")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.ROOT)
    args = parser.parse_args(argv)
    plan = trial.load_plan(args.root)
    with closing(service.read_pilot(args.root/"pilot.sqlite3")) as db:
        db.execute("BEGIN")
        result = summarize(db, plan, service.now())
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
