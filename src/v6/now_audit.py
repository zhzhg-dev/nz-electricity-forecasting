"""Retrospective UNI nowcast comparison on actual EMI vintages. No trial credit."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT, ZONE
from src.models.registry import HISTORY
from src.v5 import service
from src.v6 import long_gap, now_score, nowcast, trial

ACCEPTED = (*service.ALLOWED, "review", "blocked")
BANDS = ("1-7", "8-12", "13-24", "25-36", "over_36", "unknown")


@dataclass
class _Case:
    issue: pd.Timestamp
    state: str
    reason: str = ""
    band: str = "unknown"
    receipt: int | None = None
    label: float | None = None
    errors: tuple | None = None


def _match(issue, attempts, receipts):
    if not attempts:
        return _Case(issue, "no_attempt", "no_attempt")
    state, reason, finished = attempts[-1]
    if state not in ACCEPTED:
        return _Case(issue, state if state in ("failed", "missed") else "other", "failed_or_missed")
    if reason.startswith("source:") or reason == "source_changed":
        return _Case(issue, state, "failed_or_missed")
    if finished >= issue.value:
        return _Case(issue, state, "late_completion")
    start = (issue-trial.MARGIN).value
    if len(attempts) > 1:
        start = max(start, attempts[-2][2]+1)
    pos = bisect_right(receipts, finished)-1
    if pos < 0 or receipts[pos] < start:
        return _Case(issue, state, "no_receipt")
    return _Case(issue, state, receipt=receipts[pos])


def _snapshot(db, plan, stamp):
    """Read the minimum ledger slice; a CLI reader releases SQLite before inference."""
    stop = min(plan.last, stamp.floor(SLOT))
    attempts = defaultdict(list)
    for issue, state, reason, finished in db.execute(
            "SELECT issue,state,reason,finished FROM attempts WHERE issue BETWEEN ? AND ? "
            "AND finished<=? ORDER BY issue,finished,id", (plan.first.value, stop.value, stamp.value)):
        attempts[issue].append((state, reason, finished))
    receipts = [r[0] for r in db.execute("SELECT seen FROM receipts WHERE seen>=? AND seen<? ORDER BY seen",
                                          ((plan.first-trial.MARGIN).value, stop.value))]
    cases = []
    for issue in pd.date_range(plan.first, stop, freq=SLOT):
        case = _match(issue, attempts[issue.value], receipts)
        if issue + service.LABEL_AGE > stamp:
            case.reason = "pending"
        elif case.receipt is not None:
            case.label = now_score.label(db, issue, stamp)
        cases.append(case)
    last = max((c.receipt for c in cases if c.receipt is not None), default=None)
    events = [] if last is None else db.execute(
        "SELECT seen,slot,mw FROM events WHERE seen<=? AND slot BETWEEN ? AND ? ORDER BY seen",
        (last, (plan.first-HISTORY*SLOT).value, last-SLOT.value)).fetchall()
    return cases, events


def _evaluate(cases, events, model):
    # Sweep once, replacing each slot even on a null retraction. No later vintage
    # (including one received after the original download but before issue) enters.
    values, cursor = {}, 0
    for case in cases:
        if case.receipt is None:
            continue
        while cursor < len(events) and events[cursor][0] <= case.receipt:
            _, slot, mw = events[cursor]
            values[slot] = mw
            cursor += 1
        # Same grid as now_live. The closing period is still incomplete. Pad one
        # unused leading value for lag_features' shifted-origin history check.
        index = pd.date_range(end=case.issue-SLOT, periods=HISTORY+1, freq=SLOT)
        loads = pd.Series([values.get(t) for t in index.as_unit("ns").asi8], index=index, dtype=float)
        loads.iloc[[0, -1]] = np.nan
        valid = loads.last_valid_index()
        if valid is None:
            case.reason = case.reason or "missing_history"
            continue
        tail = int((case.issue-valid-SLOT)/SLOT)
        case.band = BANDS[bisect_right((8, 13, 25, 37), tail)]
        if case.reason:
            continue
        if tail > long_gap.HIGH:
            case.reason = "unsupported_gap"
        elif loads.iloc[1:].isna().sum()-tail > 6:
            case.reason = "fragmented_history"
        elif loads.iloc[HISTORY-336*np.arange(1, 5)].isna().all():
            case.reason = "missing_seasonal"
        elif case.label is None:
            case.reason = "missing_label"
        else:
            x, anchor = nowcast.design(loads, HISTORY+1, tail)
            estimate = float(nowcast.predict(model, x, anchor)[0])
            case.errors = abs(estimate-case.label), abs(float(x[0, 4])-case.label)


def _metrics(cases):
    missing = Counter(c.reason for c in cases if c.reason)
    pairs = [c for c in cases if c.errors is not None]
    result = dict(scheduled=len(cases), mature=len(cases)-missing["pending"],
                  eligible=len(pairs)+missing["missing_label"], paired=len(pairs),
                  dates=len({c.issue.tz_convert(ZONE).date() for c in pairs}),
                  excluded=dict(sorted(missing.items())))
    if pairs:
        prior, baseline = np.mean([c.errors for c in pairs], axis=0).tolist()
        result.update(prior_mae_mw=prior, seasonal_mae_mw=baseline,
                      paired_delta_mw=prior-baseline,
                      improvement_pct=100*(baseline-prior)/baseline if baseline else None)
    return result


def _report(cases, events):
    version, model = nowcast.load()
    _evaluate(cases, events, model)
    return dict(mode="retrospective_only", trial_credit=0, version=version, **_metrics(cases),
                by_gap={b: _metrics([c for c in cases if c.band == b]) for b in BANDS},
                by_state={s: _metrics([c for c in cases if c.state == s])
                          for s in sorted({c.state for c in cases})})


def audit(db, plan, stamp):
    """Caller supplies a consistent read transaction. No event, log or URL is returned."""
    return _report(*_snapshot(db, plan, utc(stamp)))


def replay(root, stamp=None):
    """Release the read transaction before replaying model inference."""
    plan = trial.load_plan(root)
    with closing(service.read_pilot(root/"pilot.sqlite3")) as db:
        db.execute("BEGIN")
        snapshot = _snapshot(db, plan, service.now() if stamp is None else utc(stamp))
    return _report(*snapshot)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.ROOT)
    args = parser.parse_args(argv)
    print(json.dumps(replay(args.root), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
