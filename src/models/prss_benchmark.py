"""One-hour Ōtāhuhu nodal spike replay against official PRSS forecast vintages."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.ingestion.prss import HALF_HOUR, TZ, collect

HORIZON = pd.Timedelta(hours=1)
PRICE_MATURITY = pd.Timedelta(days=7)
FEATURES = ["prss", "revision", "age_minutes", "vintage_count", "sin_hour", "cos_hour"]


def local_midnight(value: date) -> pd.Timestamp:
    return pd.Timestamp(value, tz=TZ).tz_convert("UTC")


def make_replay(
    forecasts: pd.DataFrame, finals: pd.DataFrame, start: date, stop: date,
    lag_minutes: int = 10,
) -> pd.DataFrame:
    """Keep two last eligible vintages per target. Preserve missing runs and labels."""
    if lag_minutes < 0:
        raise ValueError("A release delay must be non-negative")
    grid = pd.date_range(local_midnight(start), local_midnight(stop), freq="30min", inclusive="left")
    rows = pd.DataFrame({"target": grid, "issue": grid - HORIZON})
    candidates = forecasts.drop_duplicates().merge(rows, on="target", validate="many_to_one")
    if candidates.duplicated(["target", "run"]).any():
        raise ValueError("Conflicting PRSS price for identical node/target/run")
    if finals.duplicated("target").any():
        raise ValueError("Duplicate nodal final settlement price")
    available = candidates.run + pd.Timedelta(minutes=lag_minutes)
    eligible = candidates.loc[available <= candidates.issue].sort_values(["target", "run"]).copy()
    grouped = eligible.groupby("target")
    eligible["revision"] = grouped.prss.diff()
    eligible["vintage_count"] = grouped.cumcount() + 1
    eligible["age_minutes"] = (eligible.issue - eligible.run).dt.total_seconds() / 60
    newest = eligible.drop_duplicates("target", keep="last").drop(columns="issue")
    replay = rows.merge(newest, how="left", on="target").merge(finals, how="left", on="target")
    local = replay.target.dt.tz_convert(TZ)
    angle = 2 * np.pi * (local.dt.hour + local.dt.minute / 60) / 24
    replay["sin_hour"], replay["cos_hour"] = np.sin(angle), np.cos(angle)
    return replay


def budget_cutoff(validation_scores: np.ndarray, days: float, weekly_budget: int) -> float:
    """Allow at most this many alerts/week on the validation window (ties conservative)."""
    allowed = min(int(np.floor(weekly_budget * days / 7)), len(validation_scores))
    scores = np.sort(validation_scores)[::-1]
    if allowed == len(scores):
        return float(scores[-1])
    return float(np.nextafter(scores[allowed], np.inf))


def event_metrics(test: pd.DataFrame, alert: pd.Series, price_cut: float) -> dict:
    positives = test.loc[test.final.gt(price_cut), ["target", "issue"]].copy()
    positives["event"] = positives.target.diff().ne(HALF_HOUR).cumsum()
    lead = []
    for _, group in positives.groupby("event"):
        first = group.target.iloc[0]
        issued = group.loc[alert.reindex(group.index, fill_value=False) & group.issue.lt(first), "issue"]
        if len(issued):
            lead.append(float((first - issued.min()).total_seconds() / 60))
    return {
        "actual_event_count": int(positives.event.nunique()), "events_warned_before_start": len(lead),
        "median_event_lead_minutes": float(np.median(lead)) if lead else None,
    }


def evaluate(replay: pd.DataFrame, validation_start: date, test_start: date, stop: date,
             weekly_budget: int = 3) -> tuple[dict, pd.DataFrame]:
    valid_boundary, test_boundary = local_midnight(validation_start), local_midnight(test_start)
    # The final price available in the archive is a label only. Remove seven days
    # before each cut as a maturity proxy (publication timestamps are absent).
    train_mask = replay.target.add(HALF_HOUR + PRICE_MATURITY).le(valid_boundary)
    valid_mask = replay.issue.ge(valid_boundary) & replay.target.add(HALF_HOUR + PRICE_MATURITY).le(test_boundary)
    test = replay.loc[replay.issue.ge(test_boundary) & replay.target.lt(local_midnight(stop))].copy()
    train_labels = replay.loc[train_mask, "final"].dropna()
    if not len(train_labels):
        raise ValueError("No labelled training history")
    price_cut = float(train_labels.quantile(.95))
    paired = replay.prss.notna() & replay.final.notna()
    train = replay[train_mask & paired]
    valid = replay[valid_mask & paired]
    test_paired = test.dropna(subset=["prss", "final"])
    if valid.empty or test_paired.empty:
        raise ValueError("No matched PRSS/final rows in a calibration or evaluation window")
    y = train.final.gt(price_cut).astype(int)
    test_y = test_paired.final.gt(price_cut).astype(int)
    if y.nunique() < 2:
        raise ValueError("Training has fewer than two spike classes")
    summaries, scored = {}, test[["issue", "target", "run", "prss", "final"]].copy()
    study = {"price_threshold_nzd_mwh": price_cut, "train_rows": len(train),
             "train_label_rows": len(train_labels), "validation_rows": len(valid), "test_grid": len(test),
             "test_labelled": int(test.final.notna().sum()), "test_paired": len(test_paired),
             "test_spike_periods_on_grid": int(test.final.gt(price_cut).sum()),
             "test_paired_spike_periods": int(test_y.sum()), "validation_alert_budget_per_week": weekly_budget,
             "models": summaries}
    methods = {
        "official_prss_rank": None,
        "logistic": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                  LogisticRegression(C=1, max_iter=1000)),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=100, min_samples_leaf=40,
                                                                 l2_regularization=1, early_stopping=False,
                                                                 random_state=42),
    }
    validation_days = replay.loc[valid_mask, "target"].size / 48
    for name, estimator in methods.items():
        if estimator is None:
            calibration, scores = valid.prss.to_numpy(), test_paired.prss.to_numpy()
        else:
            estimator.fit(train[FEATURES], y)
            calibration = estimator.predict_proba(valid[FEATURES])[:, 1]
            scores = estimator.predict_proba(test_paired[FEATURES])[:, 1]
        cutoff = budget_cutoff(calibration, validation_days, weekly_budget)
        alarm = pd.Series(scores >= cutoff, index=test_paired.index)
        hit = int((alarm & test_y.eq(1)).sum())
        false = int((alarm & test_y.eq(0)).sum())
        summaries[name] = {
            "cutoff": cutoff, "ap": float(average_precision_score(test_y, scores)) if test_y.sum() else None,
            "brier": None if estimator is None else float(brier_score_loss(test_y, scores)),
            "actual_alerts": int(alarm.sum()), "true_alert_periods": hit, "false_alert_periods": false,
            "false_alerts_per_calendar_week": false * 336 / len(test),
            **event_metrics(test, alarm, price_cut),
        }
        scored.loc[test_paired.index, name] = scores
        scored.loc[test_paired.index, name + "_alert"] = alarm
    return study, scored


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--node", default="OTA2201")
    for name, default in [("start", "2026-01-01"), ("validation-start", "2026-03-01"),
                          ("test-start", "2026-04-01"), ("stop", "2026-05-01")]:
        cli.add_argument("--" + name, type=date.fromisoformat, default=default)
    cli.add_argument("--cache", type=Path, default=Path("data/raw/prss"))
    cli.add_argument("--output", type=Path, default=Path("reports/prss_run"))
    cli.add_argument("--lag-minutes", type=int, default=10)
    args = cli.parse_args()
    if not args.start < args.validation_start < args.test_start < args.stop or args.lag_minutes < 0:
        cli.error("Require chronological split boundaries and a nonnegative release lag")
    forecasts, finals, manifest = collect(args.start, args.stop, args.node, args.cache)
    replay = make_replay(forecasts, finals, args.start, args.stop, args.lag_minutes)
    with threadpool_limits(limits=2):
        summary, scores = evaluate(replay, args.validation_start, args.test_start, args.stop)
    summary.update({"node": args.node, "horizon_minutes_to_period_start": 60,
                    "assumed_release_lag_minutes": args.lag_minutes, "maturity_embargo_days": 7,
                    "boundaries_nz": list(map(str, [args.start, args.validation_start, args.test_start, args.stop]))})
    args.output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output / "predictions.csv.gz", index=False)
    (args.output / "sources.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
