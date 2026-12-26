"""Private, independent six-hour shadow estimates and read-only as-of replay."""
from contextlib import closing
import json
import sqlite3

import numpy as np
import pandas as pd

from src.ingestion.vintages import as_of, utc
from src.models.demand_v2 import SLOT
from src.models.registry import digest
from src.shadow import input_digest
from src.v5 import profile, service
from src.v6 import long_gap as gap

FILE = "long-gap.sqlite3"
LOCK = (gap.LEAD+1)*SLOT + service.LABEL_AGE
REASONS = {("blocked", "stale_readings"), ("review", "long_delay")}


def basis(db, issue, cutoff):
    """The completed primary decision and latest receipt available to that decision."""
    from src.v6.trial import MARGIN

    start = issue-MARGIN
    if not start <= cutoff < issue:
        return None
    attempt = db.execute("SELECT state,reason,finished FROM attempts WHERE issue=? AND finished<=? "
                         "ORDER BY finished DESC,id DESC LIMIT 1",
                         (issue.value, cutoff.value)).fetchone()
    if not attempt or attempt[:2] not in REASONS:
        return None
    receipt = db.execute("SELECT seen,hash FROM receipts WHERE seen BETWEEN ? AND ? "
                         "ORDER BY seen DESC LIMIT 1", (start.value, attempt[2])).fetchone()
    return (attempt[0], receipt) if receipt else None


def candidate(db, issue, cutoff):
    """Read one completed attempt and its input vintage, never subsequent revisions."""
    source = basis(db, issue, cutoff)
    if source is None:
        return None
    state, receipt = source
    received = pd.Timestamp(receipt[0], tz="UTC")
    loads = profile.request_window(as_of(db, received), received)
    prediction = gap.estimate(loads, received)
    if prediction is None:
        return None
    return dict(**prediction, mode="shadow_only", issue_utc=issue.isoformat(),
                target_start_utc=(issue+gap.LEAD*SLOT).isoformat(), primary_state=state,
                source_sha256=receipt[1], received_utc=received.isoformat(),
                input_sha256=input_digest(loads, received))


def capture(root, db, plan, issue, clock):
    """Never opens the primary for writing. Failure cannot invalidate a primary result."""
    if not plan.first <= issue <= plan.last or (root/"STOP").exists():
        return "skipped"
    start = clock()
    item = candidate(db, issue, start)
    if item is None:
        return "skipped"
    item["plan_sha256"] = plan_id(plan)
    payload = json.dumps(item, allow_nan=False)
    with closing(sqlite3.connect(root/FILE, timeout=1)) as side:
        side.executescript("""
            CREATE TABLE IF NOT EXISTS estimates (
                issue INTEGER PRIMARY KEY, finished INTEGER NOT NULL CHECK(finished<issue),
                payload TEXT NOT NULL);
            CREATE TRIGGER IF NOT EXISTS no_change BEFORE UPDATE ON estimates
                BEGIN SELECT RAISE(ABORT,'Immutable shadow'); END;
            CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON estimates
                BEGIN SELECT RAISE(ABORT,'Immutable shadow'); END;
        """)
        with side:
            side.execute("BEGIN IMMEDIATE")
            existing = side.execute("SELECT payload FROM estimates ORDER BY issue LIMIT 1").fetchone()
            if existing and json.loads(existing[0])["plan_sha256"] != item["plan_sha256"]:
                raise ValueError("wrong_shadow_plan")
            finished = clock()
            if finished < start or finished >= issue or (root/"STOP").exists():
                return "missed"
            cursor = side.execute("INSERT INTO estimates VALUES(?,?,?) ON CONFLICT(issue) DO NOTHING",
                                  (issue.value, finished.value, payload))
            return "recorded" if cursor.rowcount else "duplicate"


def plan_id(plan):
    return digest(json.dumps(plan.fields(), sort_keys=True).encode())


def summarize(db, items, stamp):
    """Pair at target-end + seven days, including exact deadline but no later revision."""
    from src.v6.grid_model import label

    by_version = {}
    for row in items:
        version = row["version"]
        scores = by_version.setdefault(version, dict(total=0, mature=0, paired=0, values=[]))
        scores["total"] += 1
        issue = utc(row["issue_utc"])
        target = issue+gap.LEAD*SLOT
        if target != utc(row["target_start_utc"]):
            raise ValueError("shadow_target_mismatch")
        deadline = issue+LOCK
        if deadline > stamp:
            continue
        scores["mature"] += 1
        actual = label(db, issue, stamp)
        if actual is not None:
            scores["paired"] += 1
            scores["values"].append((abs(actual-row["p50"]), abs(actual-row["seasonal_mw"]),
                                     row["p05"] <= actual <= row["p95"]))
    for group in by_version.values():
        values = group.pop("values")
        if values:
            mae, baseline, coverage = np.mean(values, axis=0)
            group.update(mae_mw=float(mae), seasonal_mae_mw=float(baseline), coverage=float(coverage))
    return dict(total=len(items), by_version=by_version)


def stored(root, plan, stamp):
    """Read pre-deadline records only. A replay has no row in this database."""
    from src.v6.trial import MARGIN

    path = root/FILE
    if path.is_file():
        expected = plan_id(plan)
        with closing(service.read_pilot(path)) as side:
            for issue, finished, raw in side.execute(
                    "SELECT issue,finished,payload FROM estimates WHERE finished<=? ORDER BY issue",
                    (stamp.value,)):
                item = json.loads(raw)
                if (item["plan_sha256"] != expected or utc(item["issue_utc"]).value != issue
                        or issue % SLOT.value or not plan.first.value <= issue <= plan.last.value):
                    raise ValueError("wrong_shadow_plan")
                if not issue-MARGIN.value <= utc(item["received_utc"]).value <= finished < issue:
                    raise ValueError("invalid_shadow_timing")
                yield pd.Timestamp(finished, tz="UTC"), item


def status(root, db, plan, stamp, *, evidence=False):
    """Sidecar rows only. An offline replay never appears here."""
    from src.v6 import gap_evidence

    records = list(stored(root, plan, stamp))
    verified = gap_evidence.summarize(db, records, stamp)
    # Keep the compact API but use the same verified pairs as the detailed view.
    versions = {}
    for version, group in verified["by_version"].items():
        summary = group["total"]
        fields = ("mature", "paired", "mae_mw", "seasonal_mae_mw", "coverage")
        versions[version] = {"total": summary["recorded"],
                             **{key: summary[key] for key in fields if key in summary}}
    result = dict(mode="shadow_only", total=len(records), by_version=versions,
                  latest=records[-1][1] if records else None)
    if evidence:
        result["evidence"] = verified
    return result


def replay(root):
    """Counterfactual only: reconstruct historical inputs without writing estimates."""
    from src.v6.trial import load_plan

    plan = load_plan(root)
    stamp = service.now()
    end = min(plan.last, stamp.floor(SLOT))
    with closing(service.read_pilot(root/"pilot.sqlite3")) as db:
        db.execute("BEGIN")
        rows = db.execute("SELECT issue,max(finished) FROM attempts WHERE issue BETWEEN ? AND ? "
                          "AND finished<issue AND state IN ('review','blocked') GROUP BY issue ORDER BY issue",
                          (plan.first.value, end.value)).fetchall()
        items = []
        for key, when in rows:
            item = candidate(db, pd.Timestamp(key, tz="UTC"), pd.Timestamp(when, tz="UTC"))
            if item:
                items.append(item)
        return dict(mode="offline_replay_not_issued", reviewed_or_blocked=len(rows),
                    **summarize(db, items, stamp))


if __name__ == "__main__":
    from src.v6.trial import ROOT

    print(json.dumps(replay(ROOT), indent=2, allow_nan=False))
