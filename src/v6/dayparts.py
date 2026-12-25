"""Read-only official V6 coverage by NZ issue hour and +6 h target hour."""
import argparse
from contextlib import closing
from itertools import groupby
import json
from math import fsum
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT, ZONE
from src.v5 import service
from src.v6 import feed_audit, trial

HOURS = range(0, 24, 6)
LOOKBACK = 9*48
LEAD = 12*SLOT


def _section(times, groups, metrics):
    return dict(first_utc=times[0].isoformat() if len(times) else None,
                last_utc=times[-1].isoformat() if len(times) else None,
                bands={f"{h:02d}": metrics(groups[h]) for h in HOURS},
                total=metrics([row for h in HOURS for row in groups[h]]))


def _availability(db, plan, stamp):
    stop = min(plan.last, stamp.floor(SLOT))
    start = max(plan.first, stop-(LOOKBACK-1)*SLOT)
    issues = pd.date_range(start, stop, freq=SLOT)
    span = SimpleNamespace(first=start, last=stop)
    hourly = feed_audit.summarize(db, span, stamp)["by_nz_hour"]
    local = issues.tz_convert(ZONE)
    groups = {h: [(hourly[f"{i:02d}"], set(local[local.hour == i].date))
                  for i in range(h, h+6)] for h in HOURS}

    def metrics(rows):
        fields = ("scheduled", "attempted", "no_attempt", "receipts", "failed",
                  "blocked", "review", "eligible")
        counts = {k: sum(row[k] for row, _ in rows) for k in fields}
        n = counts["scheduled"]
        return dict(**counts, dates=len(set().union(*(dates for _, dates in rows))),
                    eligible_fraction=counts["eligible"]/n if n else None)

    return _section(issues, groups, metrics)


def _scores(rows):
    matured = sum(n for _, n, _ in rows)
    versions = [v for _, _, group in rows for v in group]
    paired = sum(v["n"] for v in versions)
    covered = sum(round(v["coverage"]*v["n"]) for v in versions)

    def mean(key):
        return fsum(v[key]*v["n"] for v in versions)/paired if paired else None

    return dict(dates=len({d for d, _, _ in rows}), matured=matured, paired=paired,
                paired_dates=len({d for d, _, group in rows if group}),
                paired_fraction=paired/matured if matured else None,
                median_mae_mw=mean("median_mae_mw"), seasonal_mae_mw=mean("seasonal_mae_mw"),
                covered=covered, coverage=covered/paired if paired else None,
                high_n=sum(v["high_n"] for v in versions))


def _accuracy(db, plan, stamp):
    stop = min(plan.last, (stamp-trial.LOCK).floor(SLOT))
    targets = pd.date_range(plan.first, stop, freq=SLOT)+LEAD
    groups = {h: [] for h in HOURS}

    def block(target):
        local = target.tz_convert(ZONE)
        return local.date(), local.hour//6*6

    # score reads the entire closed issue range. Never pass disjoint days as one
    # range: the intervening hours would be counted in the wrong band.
    for (date, hour), run in groupby(targets, key=block):
        issues = pd.DatetimeIndex(list(run))-LEAD
        scored = service.score(db, issues)
        groups[hour].append((date, len(issues), scored["by_version"]))
    return _section(targets, groups, _scores)


def summarize(db, plan, stamp):
    """Last 432 elapsed issues vs all mature target starts on one read snapshot.

    Dates count distinct scheduled local dates, not independent observations.
    MAEs and interval coverage are conditional on paired official forecasts only.
    """
    stamp = utc(stamp)
    return dict(as_of_utc=stamp.isoformat(), timezone=ZONE, lead_hours=6,
                by_issue=_availability(db, plan, stamp), by_target=_accuracy(db, plan, stamp))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.ROOT)
    args = parser.parse_args(argv)
    plan = trial.load_plan(args.root)
    with closing(service.read_pilot(args.root/"pilot.sqlite3")) as db:
        db.execute("BEGIN")
        result = summarize(db, plan, service.now())
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
