"""Read-only QA for public EMI integration checks, never trial delivery credit."""
import argparse
from contextlib import closing
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT
from src.v6.offhost import FORMAT, MARKER, MARGIN

REPO = "zhzhg-dev/nz-electricity-forecasting"
EVENTS = ("schedule", "push", "workflow_dispatch", "local")
STATES = ("checked", "late", "unavailable", "invalid", "expired")


@dataclass(frozen=True)
class Check:
    event: str
    state: str
    issue: pd.Timestamp
    started: pd.Timestamp
    finished: pd.Timestamp
    received: pd.Timestamp | None
    primary: str | None
    model: str | None
    late_probe: str | None = None


def _stamp(value):
    if not isinstance(value, str) or not re.fullmatch(
            r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,9})?(?:Z|\+00:00)", value):
        raise ValueError("Expected ISO UTC timestamp")
    return utc(value)


def _parse(raw, expected):
    row = json.loads(raw)
    event, state = row["event"], row["state"]
    run, attempt = row["run_id"], row["run_attempt"]
    if (row["format"] != FORMAT or event not in EVENTS or state not in STATES
            or not re.fullmatch(r"[1-9][0-9]*", attempt)
            or not (run == "local" if event == "local" else re.fullmatch(r"[1-9][0-9]*", run))
            or (expected and (run, attempt, event) != expected)):
        raise ValueError("Unexpected check identity")
    start, issue, finish = (_stamp(row[k+"_utc"]) for k in ("started", "issue", "finished"))
    seen = _stamp(row["received_utc"]) if row.get("received_utc") is not None else None
    primary, model = row.get("primary"), row.get("model")
    if (issue != issue.floor(SLOT) or start < issue-SLOT or finish < start
            or (state not in ("late", "expired") and start >= issue)
            or (seen is not None and not start <= seen <= finish)):
        raise ValueError("Invalid chronology")
    if state == "checked" and (seen is None or finish >= issue
                               or primary not in ("ready", "delayed", "review", "blocked")
                               or model not in ("profile", "long_gap", "none")):
        raise ValueError("Invalid or late model check")
    if state != "checked" and (seen is not None or model is not None or primary is not None):
        raise ValueError("Unexpected check fields")
    probe = None
    if "health" in row:
        if (not isinstance(row["health"], dict) or event != "schedule" or state != "late"
                or start < issue or row.get("error") != "runner_setup"):
            raise ValueError("Unexpected late probe")
        probe = row["health"]["state"]
        if probe not in ("reachable", "unavailable", "invalid"):
            raise ValueError("Invalid probe status")
    key = run, attempt, start if event == "local" else None
    return key, Check(event, state, issue, start, finish, seen, primary, model, probe)


def _counts(rows):
    checked = [r for r in rows if r.state == "checked"]
    return dict(attempted=sum(r.state != "expired" for r in rows),
                received=sum(r.received is not None for r in rows),
                early_receipts=sum(r.received < r.issue-MARGIN for r in checked),
                in_window_receipts=sum(r.received >= r.issue-MARGIN for r in checked),
                checked=len(checked), distinct_checked_issues=len({r.issue for r in checked}),
                model_checks=sum(r.model != "none" for r in checked),
                profile=sum(r.model == "profile" for r in checked),
                long_gap=sum(r.model == "long_gap" for r in checked),
                failures=sum(r.state in ("unavailable", "invalid") for r in rows),
                late=sum(r.state == "late" for r in rows),
                late_probes={s: sum(r.late_probe == s for r in rows)
                             for s in ("reachable", "unavailable", "invalid")},
                expired=sum(r.state == "expired" for r in rows))


def _overlap(rows, missing):
    # A rerun can coincide with an early check; count that boundary only once.
    hits = [r for r in rows if r.state == "checked" and r.issue in missing]
    issues = {r.issue for r in hits}
    within = {r.issue for r in hits if r.received >= r.issue-MARGIN}
    return dict(distinct_issues=len(issues), in_window_receipts=len(within),
                early_receipts_only=len(issues-within),
                in_window_starts=len({r.issue for r in hits if r.started >= r.issue-MARGIN}))


def compare(rows, root, now):
    from src.v5.service import read_pilot
    from src.v6.trial import load_plan

    plan = load_plan(root)
    stop = min(now.floor(SLOT), plan.last)
    missing = set(pd.date_range(plan.first, stop, freq=SLOT))
    with closing(read_pilot(root/"pilot.sqlite3")) as db:
        for (issue,) in db.execute("SELECT DISTINCT issue FROM attempts WHERE issue BETWEEN ? AND ? "
                                   "AND finished<=?", (plan.first.value, stop.value, now.value)):
            missing.discard(pd.Timestamp(issue, tz="UTC"))
    remote = [r for r in rows if r.event != "local"]
    return dict(local_no_attempt=len(missing), all_remote=_overlap(remote, missing),
                scheduled_only=_overlap([r for r in remote if r.event == "schedule"], missing))


def audit(sources, *, root=None, now=None):
    """Consume (expected identity or None, lines) pairs; keep only validated metadata."""
    records, conflicts = {}, set()
    duplicates = invalid = missing = 0
    missing_by_event = dict.fromkeys(EVENTS, 0)
    for expected, lines in sources:
        found = False
        for line in lines:
            _, marker, raw = line.partition(MARKER)
            if not marker:
                continue
            try:
                key, check = _parse(raw, expected)
            except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                invalid += 1
                continue
            found = True
            if key in records:
                if records[key] == check:
                    duplicates += 1
                else:
                    conflicts.add(key)
            else:
                records[key] = check
        missing += not found
        if not found and expected:
            missing_by_event[expected[2]] += 1
    rows = [record for key, record in records.items() if key not in conflicts]
    report = dict(mode="integration_qa_only", trial_credit=0, missing_logs=missing,
                  invalid_markers=invalid, duplicates=duplicates, conflicting_attempts=len(conflicts),
                  **_counts(rows), by_event={e: dict(missing_logs=missing_by_event[e],
                      **_counts([r for r in rows if r.event == e])) for e in EVENTS})
    if root is not None:
        report["comparison"] = compare(rows, root, utc(now) if now is not None else pd.Timestamp.now(tz="UTC"))
    return report


def recent(limit, gh):
    """Only completed runs on main, matching each marker to its GitHub attempt."""
    if not 1 <= limit <= 50:
        raise ValueError("Expected between 1 and 50 runs")
    # gh run view may cache zipped job logs. Isolate and discard its cache.
    with TemporaryDirectory(prefix="emi-log-qa-") as cache:
        env = dict(os.environ, GH_HOST="github.com", GH_CACHE_DIR=cache, XDG_CACHE_HOME=cache,
                   GH_PROMPT_DISABLED="1", GH_PAGER="cat", GH_NO_UPDATE_NOTIFIER="1")

        def call(*args):
            return subprocess.run([gh, "run", *args, "--repo", REPO], check=True, shell=False,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                                  timeout=30, encoding="utf-8", errors="replace").stdout

        runs = json.loads(call("list", "--workflow", "emi-check.yml", "--branch", "main",
                               "--status", "completed", "--limit", str(limit),
                               "--json", "databaseId,attempt,event"))
        for row in runs[:limit]:
            run, attempt, event = str(row["databaseId"]), str(row["attempt"]), row["event"]
            if (not re.fullmatch(r"[1-9][0-9]*", run) or not re.fullmatch(r"[1-9][0-9]*", attempt)
                    or event not in EVENTS or event == "local"):
                raise ValueError("Unexpected GitHub run")
            try:
                lines = call("view", run, "--attempt", attempt, "--log").splitlines()
            except (OSError, subprocess.SubprocessError):
                lines = ()
            yield (run, attempt, event), lines


def files(paths):
    if not paths:
        yield None, sys.stdin
    for path in paths:
        with path.open(encoding="utf-8-sig", errors="replace") as stream:
            yield None, stream


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="*", type=Path, help="Text logs (default: stdin)")
    parser.add_argument("--recent", type=int, help="Read 1-50 completed main checks using gh")
    parser.add_argument("--gh", default="gh", help="GitHub CLI executable")
    parser.add_argument("--compare-local", action="store_true", help="Compare with V6 in read-only mode")
    args = parser.parse_args(argv)
    if args.recent is not None and (args.logs or not 1 <= args.recent <= 50):
        parser.error("--recent requires 1-50 and cannot be combined with log files")
    root = None
    if args.compare_local:
        from src.v6.trial import ROOT
        root = ROOT
    try:
        report = audit(recent(args.recent, args.gh) if args.recent else files(args.logs), root=root)
    except (OSError, subprocess.SubprocessError, sqlite3.Error, ValueError, KeyError, TypeError):
        parser.exit(1, "Unable to read check history or selected V6 ledger. Check inputs and permissions.\n")
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
