"""Read-only delivery triage. Missing logs cannot establish a host outage."""
from collections import Counter
from itertools import groupby
import sqlite3

import numpy as np
import pandas as pd

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT
from src.v5.service import ALLOWED


def _distribution(values):
    if not values:
        return dict(n=0, p50=None, p95=None)
    median, upper = np.percentile(values, [50, 95])
    return dict(n=len(values), p50=round(float(median), 2), p95=round(float(upper), 2))


def _longest(flags):
    return max((sum(group) for flag, group in groupby(flags) if flag), default=0)


def audit(db: sqlite3.Connection, when: pd.Timestamp, days: int = 7, *, since=None) -> dict:
    """One outcome per due UTC boundary, not per retry. All rates are fractions.

    The last observed attempt explains a non-delivery; an issued row takes
    precedence. Age and tail distributions describe issued rows only, including
    review. They exclude blocked inputs, so cannot measure whole-feed latency.
    """
    if type(days) is not int or not 1 <= days <= 365:
        raise ValueError("Audit range must be 1–365 whole days")
    when = utc(when)
    end = when.floor(SLOT)
    size = pd.Timedelta(days=days) // SLOT
    if since is not None:
        # A prospectively locked plan includes early outages before the first receipt.
        if utc(since).floor(SLOT) != utc(since):
            raise ValueError("Unaligned first scheduled boundary")
        first = utc(since).value
    else:
        first = db.execute("SELECT min(issue) FROM attempts WHERE finished<=?", (when.value,)).fetchone()[0]
    start = end + SLOT if first is None else max(pd.Timestamp(first, tz="UTC"), end-(size-1)*SLOT)
    grid = pd.date_range(start, end, freq=SLOT)
    due = len(grid)

    # Extract two scalars in SQLite, not 49 forecasts per issue in Python.
    rows = db.execute("""
        WITH ranked AS (
            SELECT issue, state, row_number() OVER (
                PARTITION BY issue ORDER BY finished DESC, id DESC
            ) AS position
            FROM attempts WHERE issue BETWEEN ? AND ? AND finished <= ?
        )
        SELECT issue, state, status, json_extract(payload,'$.tail_slots'),
               json_extract(payload,'$.reading_age_min')
        FROM ranked LEFT JOIN outlook USING(issue) WHERE position=1
    """, (start.value, end.value, when.value))
    outcomes = {}
    ages, tails = [], []
    blocked = 0
    for stamp, state, status, tail, age in rows:
        if status in ALLOWED:
            outcomes[stamp] = "eligible"
        elif status == "review":
            outcomes[stamp] = "review"
        else:
            outcomes[stamp] = "undelivered"
            blocked += state == "blocked"
            continue
        if tail is not None:
            tails.append(tail)
        if age is not None:
            ages.append(age)

    slots = [outcomes.get(t.value, "no_attempt") for t in grid]
    counts = Counter(slots)
    attempted = due-counts["no_attempt"]
    eligible = counts["eligible"]
    state = "full_window" if due == size else "warming_up"
    if first is None:
        state = "not_started"
    # Prioritise the largest addressable loss bucket, data first on ties.
    losses = {"check_input_feed": counts["review"] + blocked,
              "check_schedule_or_host": counts["no_attempt"],
              "check_failed_runs": counts["undelivered"] - blocked}
    action = "start_local_trial" if first is None else "finish_local_trial"
    if state == "full_window":
        action = max(losses, key=losses.get) if eligible < due else "keep_local"

    return dict(
        state=state, as_of_utc=when.isoformat(), days=days, window_slots=size,
        first_due_utc=grid[0].isoformat() if due else None,
        last_due_utc=end.isoformat() if due else None,
        scheduled=due, attempted=attempted, no_attempt=counts["no_attempt"],
        undelivered=counts["undelivered"], blocked_inputs=blocked,
        review=counts["review"], eligible=eligible,
        no_attempt_rate=counts["no_attempt"]/due if due else None,
        eligible_rate=eligible/due if due else None,
        eligible_per_attempt=eligible/attempted if attempted else None,
        longest_no_attempt_slots=_longest(x == "no_attempt" for x in slots),
        longest_ineligible_slots=_longest(x != "eligible" for x in slots),
        tail_slots=_distribution(tails), reading_age_min=_distribution(ages),
        next_action=action,
    )
