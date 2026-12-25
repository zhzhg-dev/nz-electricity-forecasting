"""Private, read-only transport audit. Only the pilot ledger can establish an attempt."""
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from statistics import median

import pandas as pd

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT
from src.v5 import collector
from src.v6.feed_audit import _TIMEOUTS

_FAILURES = {"read", "connect", "body", "busy", "budget", "clock", "stopped",
             "total", "network", "http", "invalid"}
_DAYS = (collector.FULL_DAYS, collector.RECOVERY_DAYS)


def _metadata(root, ledger, stamp):
    """Use only complete, consistent records. A conflicting duplicate voids attribution."""
    found = {}
    try:
        with (root/"activity.jsonl").open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n") or len(line) > 16384:
                    continue
                try:
                    event = json.loads(line)
                    kind = event["event"]
                    if kind not in ("failed", "issue_attempt"):
                        continue
                    number = event["attempt"]
                    if type(number) is not int or not 1 <= number <= 3:
                        continue
                    issue = utc(event["due_utc" if kind == "failed" else "issue_utc"]).value
                    key = (issue, number)
                    if key not in ledger:
                        continue
                    state, reason, finished = ledger[key]
                    logged = utc(event["at_utc"]).value
                    if not finished <= logged < issue or logged > stamp.value:
                        continue
                    if kind == "failed":
                        if state != "failed" or reason not in ("source:"+event["error"], "inference:"+event["error"]):
                            continue
                    elif (state, reason) != (event["status"], event["reason"]):
                        continue
                    stats = event["transport"]
                    days, route = stats["days"], stats["route"]
                    if type(days) is not int or days not in _DAYS or route not in ("wholesale", "all"):
                        continue
                    ms = stats.get("elapsed_ms")
                    if type(ms) is not int or not 0 <= ms <= 300_000:
                        ms = None
                    failure = stats.get("failure")
                    meta = (route, days, ms, failure if failure in _FAILURES else None)
                    if found.setdefault(key, meta) != meta:
                        found[key] = None
                except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
                    continue
    except OSError:
        return {}
    return found


def summarize(root, db, plan, stamp, slots=48):
    """Last elapsed field windows, not probes or follow-up. Caller holds a read snapshot."""
    from src.v6.trial import MARGIN

    if type(slots) is not int or slots < 1:
        raise ValueError("invalid_transport_slots")
    stamp = utc(stamp)
    end = min(stamp.floor(SLOT), plan.last)
    start = max(plan.first, end-(min(slots, int((plan.last-plan.first)/SLOT)+1)-1)*SLOT)
    windows = pd.date_range(start, end, freq=SLOT)
    ledger, counts = {}, Counter()
    for issue, state, reason, finished in db.execute("""
        SELECT issue,state,reason,finished FROM attempts
        WHERE issue BETWEEN ? AND ? AND finished>=issue-? AND finished<issue
        ORDER BY issue,id
    """, (start.value, end.value, MARGIN.value)):
        if issue % SLOT.value:
            continue
        counts[issue] += 1
        ledger[issue, counts[issue]] = state, reason, finished
    receipts = [seen for seen, in db.execute(
        "SELECT seen FROM receipts WHERE seen>=? AND seen<? ORDER BY seen",
        ((start-MARGIN).value, end.value))]
    details = _metadata(root, ledger, stamp)
    groups, failures = defaultdict(list), Counter()
    last = None
    streak = failed = received = recovered = timeouts = logged = 0
    for due in windows:
        issue = due.value
        lower = issue-MARGIN.value
        final_failure = False
        for number in range(1, counts[issue]+1):
            state, reason, finished = ledger[issue, number]
            final_failure = state == "failed" and reason.startswith("source:")
            timeout = final_failure and reason in _TIMEOUTS
            pos = bisect_right(receipts, finished)-1
            hit = not final_failure and pos >= 0 and receipts[pos] >= lower
            if hit:
                last = receipts[pos]
                received += 1
                recovered += number > 1
            lower = finished+1
            detail = details.get((issue, number))
            failure = None
            if detail:
                route, days, elapsed, failure = detail
                groups[route, days, number].append((hit, final_failure, timeout, elapsed))
                logged += 1
            if final_failure:
                failures[failure or ("unspecified_timeout" if timeout else "other")] += 1
            timeouts += timeout
        failed += final_failure
        streak = streak+1 if final_failure else 0
    routes = []
    for (route, days, number), rows in sorted(groups.items(), key=lambda pair: pair[0][2]):
        elapsed = [ms for _, _, _, ms in rows if ms is not None]
        routes.append(dict(route=route, days=days, attempt=number, attempts=len(rows),
                           receipts=sum(r[0] for r in rows), source_failed=sum(r[1] for r in rows),
                           timeout_attempts=sum(r[2] for r in rows),
                           elapsed_p50_ms=median(elapsed) if elapsed else None))
    return dict(scheduled=len(windows), attempted=len(counts), no_attempt=len(windows)-len(counts),
                attempts=len(ledger), consecutive_source_failures=streak, source_failed=failed,
                receipts=received, retry_recovered=recovered, timeout_attempts=timeouts,
                last_receipt_utc=pd.Timestamp(last, tz="UTC").isoformat() if last is not None else None,
                failure_types=dict(failures), logged_attempts=logged,
                unlogged_attempts=len(ledger)-logged, by_route=routes)
