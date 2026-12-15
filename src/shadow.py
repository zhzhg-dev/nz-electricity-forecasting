"""Optional challenger. No V4 imports in serving, replay or monitoring paths."""
import hashlib
import json
import math
from collections import Counter
from numbers import Real

import numpy as np
import pandas as pd

from src.ingestion.vintages import as_of, utc
from src.models.demand_v2 import HORIZON_STEPS, SLOT
from src.models.registry import HISTORY
from src.operations import forecasts

QUANTILES = ("p05", "p10", "p25", "p50", "p75", "p90", "p95")
LABEL_AGE = pd.Timedelta(days=7)


def input_digest(loads, cutoff):
    """Bind the exact UTC grid, cutoff, MW values and explicit holes to one request."""
    values = [[t.value, None if pd.isna(v) else float(v)] for t, v in loads.items()]
    data = json.dumps(["UNI-MW-v1", utc(cutoff).value, values],
                      separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def replay_input(db, issue, when):
    """Reconstruct the immutable issue window, not today's revision of that window."""
    issue = utc(issue)
    batch = forecasts(db, when, first_issue=issue, last_issue=issue)
    if batch.empty or "shadow_input_sha256" not in batch:
        raise ValueError("No visible shadow request")
    cutoff = utc(batch.input_cutoff_utc.iloc[0])
    grid = pd.date_range(end=issue - SLOT, periods=HISTORY, freq=SLOT)
    loads = as_of(db, cutoff).reindex(grid)
    if (not batch.input_cutoff_utc.eq(cutoff.isoformat()).all()
            or not batch.shadow_input_sha256.eq(input_digest(loads, cutoff)).all()):
        raise ValueError("Input snapshot mismatch")
    return loads


def _load():
    from src.v4.release import load_candidate
    return load_candidate()


def _predict(bundle, loads):
    from src.v4.model import predict_candidate
    return predict_candidate(bundle, loads)


def _number(value):
    if (not isinstance(value, Real) or isinstance(value, bool)
            or not math.isfinite(value) or value < 0):
        raise ValueError("Invalid shadow value")
    return float(value)


def _validated(rows, issue):
    if not isinstance(rows, list) or len(rows) != len(HORIZON_STEPS):
        raise ValueError("Require one proposal for every horizon")
    clean = []
    for row, step in zip(rows, HORIZON_STEPS):
        target = issue + step * SLOT
        if (_number(row["horizon_hours"]) != step / 2
                or utc(row["target_start_utc"]) != target):
            raise ValueError("Incorrect shadow horizon")
        values = [_number(row[q]) for q in QUANTILES]
        risk = _number(row["risk"])
        if values != sorted(values) or risk > 1:
            raise ValueError("Crossed quantiles or invalid risk")
        clean.append(dict(horizon_hours=step / 2, target_start_utc=target.isoformat(),
                          risk=risk, **dict(zip(QUANTILES, values))))
    return clean


def run_shadow(db, issue, created, loads, snapshot, clock):
    """One atomic batch after v1 commits. Discard late or invalid proposals in full."""
    version = failure = payload = None
    stage = "load"
    try:
        key, bundle = _load()
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Unversioned candidate")
        version = key
        stage = "predict"
        rows = _predict(bundle, loads.copy())
        stage = "validate"
        payload = json.dumps(_validated(rows, issue), allow_nan=False)
    except Exception as exc:
        # Optional dependency and model failures must not stop the serving loop.
        failure = f"{stage}:{type(exc).__name__}"
    with db:
        db.execute("BEGIN IMMEDIATE")
        finished = utc(clock())
        status = "failed" if failure else "ok"
        if finished < created:
            finished, status, failure = created, "failed", "clock_regressed"
        elif finished > issue:
            status, failure = "late", failure or "deadline"
        db.execute("INSERT INTO shadow_runs VALUES (?,?,?,?,?,?,?)",
                   (issue.value, finished.value, version, snapshot, status, failure,
                    payload if status == "ok" else None))
    return dict(status=status, version=version, finished_utc=finished.isoformat(),
                input_sha256=snapshot, failure=failure)


def _labels(db, grid, when):
    """The last value (including withdrawals) visible at target END + 7 days."""
    age = SLOT + LABEL_AGE
    last = min(grid[-1] + max(HORIZON_STEPS) * SLOT, when - age)
    rows = db.execute("""
        SELECT slot, mw FROM (
            SELECT slot, mw, row_number() OVER (PARTITION BY slot ORDER BY seen DESC) AS n
            FROM events WHERE slot BETWEEN ? AND ? AND seen <= slot + ?
        ) WHERE n=1 AND mw IS NOT NULL
    """, (grid[0].value, last.value, age.value))
    return {pd.Timestamp(slot, tz="UTC"): mw for slot, mw in rows}


def _scores(part):
    valid = part.dropna(subset=["actual_mw"])
    result = dict(proposed=len(part), n=len(valid), pending=int(part.pending.sum()),
                  missing_labels=len(part) - len(valid) - int(part.pending.sum()))
    if valid.empty:
        return result
    y = valid.actual_mw.to_numpy(dtype=float)
    served = valid.served_mw.to_numpy() - y
    candidate = valid.p50.to_numpy() - y
    high = y >= 1836
    # The seven symmetric quantiles give the standard median + three interval WIS.
    losses = .5 * np.abs(candidate)
    for alpha, lo, hi in ((.50, "p25", "p75"), (.20, "p10", "p90"), (.10, "p05", "p95")):
        lower, upper = valid[lo].to_numpy(), valid[hi].to_numpy()
        losses += alpha / 2 * (upper - lower) + np.maximum(lower - y, 0) + np.maximum(y - upper, 0)
        pct = round(100 * (1 - alpha))
        result[f"coverage_{pct}"] = float(((lower <= y) & (y <= upper)).mean())
        result[f"width_{pct}_mw"] = float((upper - lower).mean())
    result.update(served_mae_mw=float(np.abs(served).mean()),
                  candidate_mae_mw=float(np.abs(candidate).mean()),
                  delta_mae_mw=float((np.abs(candidate) - np.abs(served)).mean()),
                  served_bias_mw=float(served.mean()), candidate_bias_mw=float(candidate.mean()),
                  wis_mw=float(losses.mean() / 3.5),
                  brier=float(((valid.risk.to_numpy() - high) ** 2).mean()), high_n=int(high.sum()))
    if high.any():
        result.update(high_served_mae_mw=float(np.abs(served[high]).mean()),
                      high_candidate_mae_mw=float(np.abs(candidate[high]).mean()))
    return result


def _proposals(served, runs, when, labels):
    """Verify each proposal against the issued clock and request before matching."""
    pairs = []
    successful = {issue: (finished, key, sha, data)
                  for issue, finished, key, sha, status, _, data in runs if status == "ok"}
    if not successful:
        return pd.DataFrame()
    if served.empty:
        raise ValueError("Missing serving record for proposal")
    for issue, batch in served.groupby("issue_utc"):
        if issue.value not in successful:
            continue
        finished, key, sha, data = successful.pop(issue.value)
        if (not batch.created_utc.le(pd.Timestamp(finished, tz="UTC")).all()
                or finished > issue.value or "shadow_input_sha256" not in batch
                or not batch.shadow_input_sha256.eq(sha).all()):
            raise ValueError("Unpaired shadow request")
        for row, proposal in zip(batch.itertuples(), _validated(json.loads(data), issue)):
            target = row.target_start_utc
            pairs.append(dict(**proposal, version=row.version, candidate_version=key,
                              policy=row.policy, delay_minutes=row.delay_minutes,
                              served_mw=row.served_mw, actual_mw=labels.get(target),
                              pending=target + SLOT + LABEL_AGE > when))
    if successful:
        raise ValueError("Missing serving record for proposal")
    return pd.DataFrame(pairs)


def shadow_report(db, when, days=30):
    """Score only on common pairs; count outages against all elapsed UTC half-hours."""
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= 366:
        raise ValueError("Expected 1–366 days")
    # Keep all SELECTs on one snapshot even if the collector commits mid-report.
    db.execute("SAVEPOINT shadow_read")
    try:
        return _report(db, utc(when), days)
    finally:
        db.execute("RELEASE shadow_read")


def _report(db, when, days):
    grid = pd.date_range(end=when.floor(SLOT), periods=48 * days, freq=SLOT)
    params = (grid[0].value, grid[-1].value, when.value)
    served = forecasts(db, when, first_issue=grid[0], last_issue=grid[-1])
    issued = 0 if served.empty else served.issue_utc.nunique()
    requested = (served.loc[served.shadow_input_sha256.notna(), "issue_utc"].nunique()
                 if "shadow_input_sha256" in served else 0)
    runs = db.execute("""
        SELECT issue, finished, version, input_sha256, status, failure, predictions
        FROM shadow_runs WHERE issue BETWEEN ? AND ? AND finished<=? ORDER BY issue
    """, params).fetchall()
    attempts = db.execute("""
        SELECT stage, error_type FROM shadow_failures WHERE issue BETWEEN ? AND ? AND observed<=?
    """, params)
    failures = Counter(f"{stage}:{error}" for stage, error in attempts)
    failures.update(run[5] for run in runs if run[5])
    statuses = Counter(run[4] for run in runs)
    labels = _labels(db, grid, when)
    pairs = _proposals(served, runs, when, labels)
    groups = []
    if not pairs.empty:
        keys = ["version", "candidate_version", "policy", "delay_minutes", "horizon_hours"]
        for key, part in pairs.groupby(keys):
            groups.append({**dict(zip(keys, key)), **_scores(part)})
    horizons = []
    for step in HORIZON_STEPS:
        targets = grid + step * SLOT
        matured = int((targets + SLOT + LABEL_AGE <= when).sum())
        available = int(targets.isin(labels.keys()).sum())
        paired = sum(g["n"] for g in groups if g["horizon_hours"] == step / 2)
        horizons.append(dict(horizon_hours=step / 2, scheduled=len(grid),
                             matured=matured, available_labels=available, paired=paired,
                             paired_fraction=paired / matured if matured else None))
    status = "no_proposals" if pairs.empty else "awaiting_labels"
    if any(g["n"] for g in groups):
        status = "scored"
    return dict(status=status, as_of_utc=when.isoformat(), first_issue_utc=grid[0].isoformat(),
                last_issue_utc=grid[-1].isoformat(), scheduled=len(grid), served=issued,
                missed=len(grid) - issued, requested=requested, proposed=statuses["ok"],
                failed=statuses["failed"], late=statuses["late"], unresolved=requested - len(runs),
                failure_counts=dict(failures), horizons=horizons, groups=groups)
