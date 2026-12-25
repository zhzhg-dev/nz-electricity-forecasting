"""Private on-demand continuity estimate, never an issuance or a synthetic receipt."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import pandas as pd

from src.ingestion.vintages import as_of, utc
from src.models.demand_v2 import SLOT
from src.shadow import input_digest
from src.v5 import profile, service
from src.v6 import long_gap, transport, transport_audit


def cached(db, issue, cutoff):
    """Use only observations already held at the last receipt at or before cutoff."""
    issue, cutoff = utc(issue), utc(cutoff)
    if not cutoff < issue == cutoff.ceil(SLOT):
        raise ValueError("invalid_preview_clock")
    row = db.execute("SELECT max(seen) FROM receipts WHERE seen<=?", (cutoff.value,)).fetchone()
    if row[0] is None:
        return dict(state="withheld", reason="no_receipt")
    if transport.anchor(db, cutoff, issue) is None:
        return dict(state="withheld", reason="no_recent_full_history")
    seen = pd.Timestamp(row[0], tz="UTC")
    loads = profile.request_window(as_of(db, seen), cutoff)
    result = long_gap.estimate(loads, cutoff)
    if not result:
        return dict(state="withheld", reason="outside_model_support")
    return dict(state="available", **result, input_sha256=input_digest(loads, cutoff),
                receipt_utc=seen.isoformat(),
                as_of_utc=cutoff.isoformat(), reference_utc=issue.isoformat(),
                target_start_utc=(issue+long_gap.LEAD*SLOT).isoformat(),
                target_end_utc=(issue+(long_gap.LEAD+1)*SLOT).isoformat())


def inspect(db, plan, stamp):
    """Suppress previews after recovery, skipped windows, invalid input or field end."""
    from src.v6.trial import RETRY_REASONS

    stamp = utc(stamp)
    issue = stamp.ceil(SLOT)
    if not plan.first <= issue <= plan.last or stamp == issue:
        return dict(state="inactive")
    last = db.execute("SELECT issue,state,reason,finished FROM attempts WHERE finished<=? "
                      "ORDER BY issue DESC,id DESC LIMIT 1", (stamp.value,)).fetchone()
    if (not last or last[0] not in ((issue-SLOT).value, issue.value)
            or last[1] != "failed" or last[2] not in RETRY_REASONS or last[3] >= last[0]):
        return dict(state="inactive")
    if db.execute("SELECT 1 FROM receipts WHERE seen BETWEEN ? AND ? LIMIT 1",
                  (last[3], stamp.value)).fetchone():
        return dict(state="recovered")
    return cached(db, issue, stamp)


def status(root, db, plan, stamp):
    from src.v6.trial import MARGIN

    audit = transport_audit.summarize(root, db, plan, stamp)
    next_issue = stamp.floor(SLOT)+SLOT
    reduced = next_issue <= plan.last and transport.reduced_retries(db, next_issue)
    try:
        preview = inspect(db, plan, stamp)
    except (ValueError, KeyError, OSError, RuntimeError):
        preview = dict(state="withheld", reason="unverified_inputs")
    return dict(mode="diagnostic_only", trial_credit=0, release="hold",
                as_of_utc=stamp.isoformat(), transport=audit, reduced_retries=reduced,
                window_open_utc=(next_issue-MARGIN).isoformat() if next_issue <= plan.last else None,
                preview=preview)


def main():
    from src.v6 import trial

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.ROOT)
    args = parser.parse_args()
    plan = trial.load_plan(args.root)
    with closing(service.read_pilot(args.root/"pilot.sqlite3")) as db:
        db.execute("BEGIN")
        result = status(args.root, db, plan, service.now())
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
