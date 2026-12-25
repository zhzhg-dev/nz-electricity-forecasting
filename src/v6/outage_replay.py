"""Counterfactual six-hour errors after failed EMI windows. No forecast or trial credit."""
import argparse
from collections import Counter
from contextlib import closing
import json
from math import fsum
from pathlib import Path

import pandas as pd

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT, ZONE
from src.v5 import service
from src.v6 import grid_model, outage, trial


def _failures(db, plan, stamp):
    """Rank *all* attempts first: a recovered retry must not count as an outage."""
    rows = db.execute("""
        WITH runs AS (
            SELECT issue, finished, state, reason,
                   row_number() OVER (PARTITION BY issue ORDER BY finished DESC, id DESC) AS rn
            FROM attempts WHERE issue BETWEEN ? AND ? AND finished<=? AND issue%?=0
        )
        SELECT issue, finished, reason FROM runs
        WHERE rn=1 AND state='failed' AND finished>=issue-? AND finished<issue
          AND NOT EXISTS (SELECT 1 FROM receipts WHERE seen>=issue-? AND seen<issue)
        ORDER BY issue
    """, (plan.first.value, min(stamp.floor(SLOT), plan.last).value, stamp.value,
          SLOT.value, trial.MARGIN.value, trial.MARGIN.value))
    for issue, finished, reason in rows:
        if reason in trial.RETRY_REASONS:
            yield pd.Timestamp(issue, tz="UTC"), pd.Timestamp(finished, tz="UTC")


def summarize(db, plan, stamp):
    """Caller provides a consistent read transaction; return aggregate diagnostics only."""
    stamp = utc(stamp)
    pending = missing = 0
    withheld, dates, errors = Counter(), set(), []
    for issue, cutoff in _failures(db, plan, stamp):
        if issue+grid_model.LOCK > stamp:
            pending += 1
            continue
        item = outage.cached(db, issue, cutoff)
        if item["state"] == "withheld":
            withheld[item["reason"]] += 1
            continue
        if item["state"] != "available":
            raise ValueError("unknown_cached_state")
        actual = grid_model.label(db, issue, stamp)
        if actual is None:
            missing += 1
            continue
        dates.add(issue.tz_convert(ZONE).date())
        errors.append((abs(actual-item["p50"]), abs(actual-item["seasonal_mw"]),
                       item["p05"] <= actual <= item["p95"]))

    n = len(errors)
    mature = withheld.total()+missing+n
    result = dict(mode="retrospective_only", trial_credit=0, failures=mature+pending,
                  pending=pending, mature=mature, available=missing+n, withheld=withheld.total(),
                  withheld_reasons=dict(sorted(withheld.items())), missing_label=missing,
                  paired=n, dates=len(dates))
    if n:
        mae, baseline, coverage = (fsum(v)/n for v in zip(*errors))
        result.update(mae_mw=mae, seasonal_mae_mw=baseline,
                      paired_delta_mw=mae-baseline, coverage=coverage)
    return result


def replay(root, stamp=None):
    plan = trial.load_plan(root)
    with closing(service.read_pilot(root/"pilot.sqlite3")) as db:
        db.execute("BEGIN")
        return summarize(db, plan, service.now() if stamp is None else stamp)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.ROOT)
    args = parser.parse_args(argv)
    print(json.dumps(replay(args.root), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
