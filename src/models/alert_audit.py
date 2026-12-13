"""Retrospective equal-count alert rankings, not a policy available at issue time."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import ROOT
from src.ingestion.prss import HALF_HOUR, TZ
from src.models.prss_benchmark import HORIZON, event_metrics


SNAPSHOT = ROOT / "data/snapshots/prss_april_2026.csv.gz"
SHA256 = "5fc30c2efb8c86016d1a247bf57ae9c9f8d2795e494bd3dfd07ac827bcd831cb"
REPORT = ROOT / "reports/alert_audit.json"
MODELS = ("official_prss_rank", "logistic", "hist_gradient_boosting")
BUDGETS = (2, 12, 27)


def load_scored_month():
    """Check the exact hosted prediction artifact against the published study."""
    if hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest() != SHA256:
        raise ValueError("The April prediction snapshot does not match the hosted artifact")
    summary = json.loads((ROOT / "reports/prss_2026_april.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(SNAPSHOT, parse_dates=["target", "issue", "run"], float_precision="round_trip")
    start, stop = [pd.Timestamp(day, tz=TZ).tz_convert("UTC") for day in ("2026-04-01", "2026-05-01")]
    grid = pd.date_range(start + HORIZON, stop, freq=HALF_HOUR, inclusive="left")
    lag = pd.Timedelta(minutes=summary["assumed_release_lag_minutes"])
    if (not pd.DatetimeIndex(frame.target).equals(grid)
            or not (frame.target - frame.issue).eq(HORIZON).all()
            or not (frame.run + lag).le(frame.issue).all()
            or not np.isfinite(frame[["final", *MODELS]]).all().all()
            or not frame.prss.equals(frame.official_prss_rank)):
        raise ValueError("Expected a complete, issue-aligned April OTA2201 grid")
    threshold = summary["price_threshold_nzd_mwh"]
    positive = frame.final.gt(threshold)
    for model in MODELS:
        original = summary["models"][model]
        alert = frame[model].ge(original["cutoff"])
        if (not alert.equals(frame[model + "_alert"])
                or alert.sum() != original["actual_alerts"]
                or (alert & ~positive).sum() != original["false_alert_periods"]
                or not np.isclose(average_precision_score(positive, frame[model]), original["ap"])
                or any(original[key] != value for key, value in event_metrics(frame, alert, threshold).items())):
            raise ValueError(f"Snapshot does not reproduce frozen results for {model}")
    return frame, threshold


def top_k(frame, model, k):
    """Break exact score ties by earlier issue time, never by the label."""
    if not 0 < k <= len(frame) or not np.isfinite(frame[model]).all():
        raise ValueError("Need a feasible alert budget and finite scores")
    ranked = frame.sort_values([model, "issue"], ascending=[False, True])
    boundary = ranked[model].iloc[k - 1]
    alert = pd.Series(frame.index.isin(ranked.index[:k]), index=frame.index)
    tied_out = int((frame[model].eq(boundary) & ~alert).sum())
    return alert, tied_out


def audit(frame, threshold, budgets=BUDGETS):
    frame = frame.sort_values("target").reset_index(drop=True)
    positive = frame.final.gt(threshold)
    # Exclude only the initial positive run from *onset* scoring: its real
    # beginning could be earlier than the first eligible target in the replay.
    known = frame.loc[(~positive).cummax()]
    results = []
    for k in budgets:
        for model in MODELS:
            alert, tied_out = top_k(frame, model, k)
            events = event_metrics(known, alert, threshold)
            results.append({
                "k": k, "model": model, "ties_excluded_at_boundary": tied_out,
                "true_alert_periods": int((alert & positive).sum()),
                "false_alert_periods": int((alert & ~positive).sum()),
                "known_onsets": events["actual_event_count"],
                "events_warned_before_start": events["events_warned_before_start"],
                "median_event_lead_minutes": events["median_event_lead_minutes"],
            })
    return {
        "tie_break": "earlier issue time first",
        "price_threshold_nzd_mwh": threshold, "matched_periods": len(frame),
        "positive_periods": int(positive.sum()), "left_censored_runs": int(positive.iloc[0]),
        "results": results,
    }


def build_report():
    return {
        "scope": "OTA2201, April 2026; retrospective top-k, not a deployable threshold",
        "snapshot_sha256": SHA256, **audit(*load_scored_month()),
    }


if __name__ == "__main__":
    report = build_report()
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
