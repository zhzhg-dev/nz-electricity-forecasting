"""Prospective +6 h transfer during EMI outages. No issuance or additional training."""
from collections import Counter, defaultdict
from math import fsum, isfinite

import pandas as pd

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT, ZONE
from src.v6 import gap_shadow, grid_evidence, grid_model, long_gap, nowcast, outage

METHOD = "uni-outage-transfer-v1"


def _failure(db, issue, received):
    """Only this boundary's final transient failure, never an earlier one or a retry win."""
    from src.v6.trial import MARGIN, RETRY_REASONS

    start = issue-MARGIN
    last = db.execute("SELECT state,reason,finished FROM attempts WHERE issue=? "
                      "ORDER BY id DESC LIMIT 1", (issue.value,)).fetchone()
    if (not last or last[0] != "failed" or last[1] not in RETRY_REASONS
            or not start.value <= last[2] <= received.value < issue.value
            or db.execute("SELECT 1 FROM receipts WHERE seen>=? AND seen<? LIMIT 1",
                          (start.value, issue.value)).fetchone()):
        return None
    return pd.Timestamp(last[2], tz="UTC").isoformat()


def _validate(row, base, issue):
    """Check the saved pair without loading today's weights or revised input window."""
    current = row["nowcast"]
    if (row["state"] != "unmatched" or "version" in row
            or base["state"] != current["state"] or base["state"] not in ("warming_up", "predicted")
            or base["as_of_utc"] != row["received_utc"]
            or utc(base["reference_utc"]) != issue
            or utc(base["target_start_utc"]) != issue+grid_model.LEAD
            or utc(base["target_end_utc"]) != issue+grid_model.LEAD+SLOT
            or utc(current["target_start_utc"]) != issue-SLOT
            or any(current[k] != base[k] for k in ("tail_slots", "input_sha256", "last_end_utc"))
            or not long_gap.LOW <= base["tail_slots"] <= long_gap.HIGH
            or utc(base["last_end_utc"]) != issue-base["tail_slots"]*SLOT
            or not utc(base["last_end_utc"]) <= utc(base["receipt_utc"]) <= utc(base["failure_utc"])):
        raise ValueError("inconsistent_outage_pair")
    points = [base["p50"], base["seasonal_mw"]]
    if base["state"] == "predicted":
        if (current["train_n"] < grid_model.MIN_PAIRS or current["train_days"] < grid_model.MIN_DAYS
                or not current["fit_sha256"] or base["fit_sha256"] != current["fit_sha256"]):
            raise ValueError("unverified_outage_fit")
        points.extend([base["control_mw"], base["augmented_mw"]])
    elif "control_mw" in base or "augmented_mw" in base:
        raise ValueError("premature_outage_fit")
    if any(not isfinite(v) or v < 0 for v in points):
        raise ValueError("invalid_outage_point")


def estimate(db, plan, row):
    """Use only the already-fitted closing arms; leave the direct experiment untouched."""
    issue = grid_model._issue(row["issue_utc"])
    received = utc(row["received_utc"])
    if row["state"] != "unmatched" or not plan.first <= issue <= plan.last:
        return None
    failure = _failure(db, issue, received)
    if failure is None:
        return None
    current = row.get("nowcast", {})
    if current.get("state") not in ("warming_up", "predicted"):
        return dict(state="withheld", reason="no_closing_estimate")
    base = outage.cached(db, issue, received)
    if base["state"] != "available":
        return base
    version, model = nowcast.load()
    if (current["model_id"] != nowcast.MODEL_ID or current["version"] != version
            or base["version"] != long_gap.load()[0]):
        raise ValueError("incompatible_outage_model")
    base.update(state=current["state"], method=METHOD, failure_utc=failure,
                plan_sha256=gap_shadow.plan_id(plan))
    if current["state"] == "predicted":
        base["fit_sha256"] = current["fit_sha256"]
        for arm in ("control_mw", "augmented_mw"):
            base[arm] = float(nowcast.adjust(model, base["tail_slots"], current["prior_mw"],
                                             current[arm], base["p50"]))
    _validate(row, base, issue)
    return base


def _scores(cases):
    """Cases are grouped by version and NZ target band before computing errors."""
    locked = [(date, points, y) for date, points, y, pending in cases if y is not None]
    ready = [(d, p, y) for d, p, y in locked if p["state"] == "predicted"]
    pending = sum(case[-1] for case in cases)
    predicted = sum(p["state"] == "predicted" for _, p, _, _ in cases)
    result = dict(recorded=len(cases), warming_up=len(cases)-predicted, predicted=predicted,
                  pending=pending, missing_label=len(cases)-pending-len(locked),
                  baseline_paired=len(locked), paired=len(ready), dates=len({d for d, _, _ in ready}))
    for key, rows, names in (("baseline_mae_mw", locked, ("seasonal_mw", "p50")),
                             ("paired_mae_mw", ready, ("seasonal_mw", "p50", "control_mw", "augmented_mw"))):
        if rows:
            result[key] = {k: fsum(abs(y-p[k]) for _, p, y in rows)/len(rows) for k in names}
    if ready:
        by_date = defaultdict(list)
        for date, points, y in ready:
            by_date[date].append(abs(y-points["augmented_mw"])-abs(y-points["control_mw"]))
        result.update(delta_mw=fsum(map(fsum, by_date.values()))/len(ready),
                      **grid_evidence._contrast(by_date))
    return result


def summarize(db, plan, rows, stamp):
    """Only elapsed prospective records count. Legacy observations stay unscored."""
    stamp = utc(stamp)
    excluded, groups, seen = Counter(), defaultdict(list), set()
    for row in rows:
        base = row.get("outage_6h")
        if base is None or utc(row["finished_utc"]) > stamp:
            continue
        issue = grid_model._issue(row["issue_utc"])
        if issue > stamp:
            continue
        if issue in seen or not plan.first <= issue <= plan.last or utc(row["finished_utc"]) >= issue:
            raise ValueError("invalid_outage_record")
        seen.add(issue)
        if base["state"] == "withheld":
            excluded[base["reason"]] += 1
            continue
        received = utc(row["received_utc"])
        if (base["plan_sha256"] != gap_shadow.plan_id(plan)
                or not base["failure_utc"] or _failure(db, issue, received) != base["failure_utc"]
                or received > utc(row["finished_utc"])):
            raise ValueError("changed_outage_history")
        _validate(row, base, issue)
        current = row["nowcast"]
        key = ":".join([base["method"], base["version"], current["model_id"], current["version"]])
        target = (issue+grid_model.LEAD).tz_convert(ZONE)
        pending = issue+grid_model.LOCK > stamp
        actual = None if pending else grid_model.label(db, issue, stamp)
        groups[key].append((target, base, actual, pending))

    versions = {}
    for key, cases in groups.items():
        def score(subset):
            return _scores([(t.date(), p, y, pending) for t, p, y, pending in subset])

        versions[key] = dict(**score(cases), by_target={
            f"{h:02d}": score(c for c in cases if h <= c[0].hour < h+6) for h in range(0, 24, 6)})
    totals = {k: sum(g[k] for g in versions.values()) for k in (
        "recorded", "warming_up", "predicted", "pending", "missing_label", "baseline_paired", "paired")}
    return dict(mode="shadow_only", trial_credit=0, release="hold", as_of_utc=stamp.isoformat(),
                **totals, withheld=dict(sorted(excluded.items())), by_version=versions)
