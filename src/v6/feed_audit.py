"""Offline V6 feed availability, including successful reads too stale to issue."""
from bisect import bisect_right
from collections import Counter, defaultdict
from heapq import heappop, heappush

import numpy as np
import pandas as pd

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT, ZONE
from src.v5.service import ALLOWED

_TIMEOUTS = {"source:ReadTimeout", "source:ConnectTimeout", "source:Timeout"}
_MINUTE = pd.Timedelta(minutes=1).value


def _ages(db, receipts):
    """Sweep revisions once, respecting both receipt time and observation end."""
    if not receipts:
        return
    changes = db.execute("""
        SELECT max(seen, slot + ?) AS available, slot, mw FROM events
        WHERE seen <= ? AND slot <= ? ORDER BY available, seen
    """, (SLOT.value, receipts[-1], receipts[-1]-SLOT.value))
    change = next(changes, None)
    valid, newest = set(), []
    for received in receipts:
        while change and change[0] <= received:
            _, slot, mw = change
            if mw is None:
                valid.discard(slot)
            elif slot not in valid:
                valid.add(slot)
                heappush(newest, -slot)
            change = next(changes, None)
        # A null correction can retract the previously newest reading.
        while newest and -newest[0] not in valid:
            heappop(newest)
        yield (received + newest[0] - SLOT.value) / _MINUTE if newest else None


def _metrics(slots):
    """Except for attempts and timeout_attempts, counts are per due boundary."""
    counts = Counter()
    ages = []
    for runs, received, age in slots:
        if not runs:
            continue
        state, reason, _ = runs[-1]
        counts["attempted"] += 1
        counts["attempts"] += len(runs)
        counts["retried"] += len(runs) > 1
        counts["timeout_attempts"] += sum(r in _TIMEOUTS for _, r, _ in runs)
        counts["timeout_failed"] += state == "failed" and reason in _TIMEOUTS
        counts["receipts"] += received
        counts["retry_recovered"] += len(runs) > 1 and received
        counts["retry_eligible"] += len(runs) > 1 and state in ALLOWED
        counts["eligible"] += state in ALLOWED
        counts["blocked"] += state == "blocked"
        counts["review"] += state == "review"
        counts["failed"] += state in ("failed", "missed")
        if age is not None:
            ages.append(age)
    percentiles = np.percentile(ages, [50, 95, 100]) if ages else [None]*3
    dist = {k: round(float(v), 2) if v is not None else None
            for k, v in zip(("p50", "p95", "max"), percentiles)}
    return dict(scheduled=len(slots), no_attempt=len(slots)-counts["attempted"],
                reading_age_min=dict(n=len(ages), **dist),
                **{key: counts[key] for key in (
                    "attempted", "attempts", "retried", "retry_recovered", "retry_eligible",
                    "failed", "timeout_failed", "timeout_attempts", "receipts",
                    "eligible", "review", "blocked")})


def summarize(db, plan, stamp):
    """One row per elapsed field issue; group by NZ issue hour, not request hour.

    Retries recovered count successful in-window receipts, not usable forecasts.
    Ages at receipt exclude missing/incomplete observations and standalone probes.
    Use the caller's read transaction to keep all three queries on one snapshot.
    """
    from src.v6.trial import MARGIN

    now = utc(stamp)
    first, stop = plan.first, min(now.floor(SLOT), plan.last)
    runs = defaultdict(list)
    for issue, state, reason, finished in db.execute("""
        SELECT issue, state, reason, finished FROM attempts
        WHERE issue BETWEEN ? AND ? AND finished <= ? ORDER BY issue, finished, id
    """, (first.value, stop.value, now.value)):
        runs[issue].append((state, reason, finished))
    receipts = [r[0] for r in db.execute(
        "SELECT seen FROM receipts WHERE seen >= ? AND seen < ? ORDER BY seen",
        ((first-MARGIN).value, stop.value))]
    ages = dict(zip(receipts, _ages(db, receipts)))
    hours = {f"{h:02d}": [] for h in range(24)}
    timeline = []
    for due in pd.date_range(first, stop, freq=SLOT):
        attempts = runs[due.value]
        seen = None
        if attempts:
            _, reason, finished = attempts[-1]
            start = (due-MARGIN).value
            if len(attempts) > 1:
                start = max(start, attempts[-2][2]+1)
            # A probe outside this window, or a source failure, earns no receipt.
            pos = bisect_right(receipts, min(finished, due.value-1))-1
            if pos >= 0 and receipts[pos] >= start and not reason.startswith("source:"):
                seen = receipts[pos]
        timeline.append((attempts, seen is not None, ages.get(seen)))
        hours[due.tz_convert(ZONE).strftime("%H")].append(timeline[-1])
    # Consecutive elapsed slots, even across a daylight-saving change. During
    # follow-up, pin the comparison to the last issue, not the current clock.
    return dict(**_metrics(timeline), window_end_utc=stop.isoformat() if timeline else None,
                last_48=_metrics(timeline[-48:]), previous_48=_metrics(timeline[-96:-48]),
                by_nz_hour={hour: _metrics(slots) for hour, slots in hours.items()})
