"""Rebuild the issue-time UNI demand replay. Run with python -m src.models.demand_v2."""

from __future__ import annotations

import argparse
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from src.config import PATHS


SLOT = pd.Timedelta(minutes=30)
ZONE = "Pacific/Auckland"
HORIZON_STEPS = (1, 2, 12, 48)
ALPHA = 0.10


def boundary(date: str) -> pd.Timestamp:
    return pd.Timestamp(date, tz=ZONE).tz_convert("UTC")


def read_series(path: Path) -> pd.Series:
    data = pd.read_csv(path, usecols=["timestamp_utc", "demand_mw"])
    index = pd.DatetimeIndex(pd.to_datetime(data["timestamp_utc"], utc=True, errors="raise"))
    if index.empty or index.hasnans or index.has_duplicates or (index.floor("30min") != index).any():
        raise ValueError(f"{path}: require unique, non-null timestamps aligned to half hours")
    values = pd.to_numeric(data["demand_mw"], errors="raise").to_numpy(dtype=float)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError(f"{path}: invalid demand value")
    return pd.Series(values, index=index, name="demand_mw").sort_index()


def load_demand(path: Path, extra: Path | None) -> pd.Series:
    demand = read_series(path)
    if extra is not None:
        later = read_series(extra)
        if later.index.min() <= demand.index.max():
            raise ValueError("--extra-demand must begin after the base series")
        demand = pd.concat([demand, later])
    return demand.asfreq("30min")


def features(demand: pd.Series, steps: int) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """At issue t, the newest eligible observation covers [t-30min, t)."""
    if steps not in HORIZON_STEPS:
        raise ValueError(f"Unsupported horizon in half-hours: {steps}")
    x = pd.DataFrame(index=demand.index)
    latest = demand.shift(1)
    for lag in (1, 2, 3, 4, 7, 13, 49, 97, 337):
        x[f"load_lag_{lag}"] = demand.shift(lag)
    x["last_change"] = latest.diff()
    for window in (6, 48, 336):
        x[f"load_mean_{window}"] = latest.rolling(window, min_periods=window // 2).mean()
    x["load_count_48"] = latest.rolling(48, min_periods=1).count()
    # Compare target and last completed interval at identical offsets in elapsed UTC time.
    # Local calendar features below distinguish repeated/skipped NZ clock hours at DST.
    changes = pd.concat([
        demand.shift(336 * week - steps) - demand.shift(336 * week + 1)
        for week in (1, 2, 3, 4)
    ], axis=1)
    ramp = latest + changes.mean(axis=1)
    same_slots = pd.concat([demand.shift(336 * week - steps) for week in (1, 2, 3, 4)], axis=1)
    baseline = ramp.fillna(same_slots.median(axis=1)).fillna(latest.ffill())
    x["baseline_mw"] = baseline
    x["weeks_available"] = changes.count(axis=1)
    local = (x.index + steps * SLOT).tz_convert(ZONE)
    calendar = holidays.country_holidays("NZ", years=sorted(set(local.year)))
    x["hour"] = local.hour + local.minute / 60
    x["weekday"] = local.dayofweek
    x["month"] = local.month
    x["holiday"] = [int(day in calendar) for day in local.date]
    return x, demand.shift(-steps), ramp.isna()


def calibration_quantile(scores: np.ndarray) -> float:
    """Finite-sample upper order statistic; the time split is not exchangeable."""
    if len(scores) < 10 or not np.isfinite(scores).all():
        raise ValueError("Need at least ten finite calibration errors")
    rank = min(len(scores), int(np.ceil((1 - ALPHA) * (len(scores) + 1))))
    return float(np.partition(scores, rank - 1)[rank - 1])


def predict_quantiles(models: list, x: pd.DataFrame) -> tuple[np.ndarray, ...]:
    lower, point, upper = (model.predict(x) for model in models)
    # Preserve the median point forecast and enclose it when separately fitted curves cross.
    return np.minimum(lower, point), point, np.maximum(upper, point)


def interval_metrics(y, lower, upper):
    widths = upper - lower
    missed_distance = np.maximum(lower - y, 0) + np.maximum(y - upper, 0)
    return {
        "coverage": float(((lower <= y) & (y <= upper)).mean()),
        "mean_width_mw": float(widths.mean()),
        "interval_score": float((widths + (2 / ALPHA) * missed_distance).mean()),
    }


def fit_tree(x, truth, fit, quantile):
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=quantile, max_iter=125, max_leaf_nodes=31, learning_rate=0.08,
        l2_regularization=0.2, early_stopping=False, random_state=42,
    ).fit(x[fit], truth[fit])


def run_horizon(demand: pd.Series, steps: int):
    x, truth, fallback = features(demand, steps)
    issue = x.index
    start = issue + steps * SLOT
    end = start + SLOT
    observed = truth.notna()
    usable = observed & x.baseline_mw.notna()
    calibration_start, holdout_start, new_year = map(boundary, ("2025-01-01", "2025-07-01", "2026-01-01"))
    fit = usable & (end <= calibration_start)
    calibration = usable & (issue >= calibration_start) & (end <= holdout_start)
    if fit.sum() < 100 or calibration.sum() < 10:
        raise ValueError("History does not cover the configured model-training and calibration windows")
    models = [fit_tree(x, truth, fit, q) for q in (0.05, 0.5, 0.95)]
    low_cal, median_cal, high_cal = predict_quantiles(models, x[calibration])
    actual_cal = truth[calibration].to_numpy()
    fixed = calibration_quantile(np.abs(actual_cal - median_cal))
    adjustment = max(0.0, calibration_quantile(np.maximum(low_cal - actual_cal, actual_cal - high_cal)))
    high_cutoff = float(truth[fit].quantile(0.95))
    metrics, predictions = [], []
    for split, first, stop in [
        ("2025-H2", holdout_start, new_year),
        ("2026", new_year, min(boundary("2027-01-01"), issue.max() + SLOT)),
    ]:
        candidate = (issue >= first) & (end <= stop)
        test = candidate & usable
        if not test.any():
            continue
        low, median, high = predict_quantiles(models, x[test])
        actual = truth[test].to_numpy()
        base = x.baseline_mw[test].to_numpy()
        heavy = actual >= high_cutoff
        predicted_heavy = median >= high_cutoff
        lo, hi = low - adjustment, high + adjustment
        predictions.append(pd.DataFrame({
            "split": split, "issue_utc": issue[test], "target_start_utc": start[test],
            "target_end_utc": end[test], "horizon_hours": steps / 2, "actual_mw": actual,
            "baseline_mw": base, "prediction_mw": median, "lower_mw": lo, "upper_mw": hi,
            "baseline_fallback": fallback[test].to_numpy(),
        }))
        common = {
            "split": split, "horizon_hours": steps / 2, "observations": int(test.sum()),
            "eligible": int((candidate & observed).sum()), "train_n": int(fit.sum()),
            "calibration_n": int(calibration.sum()), "baseline_fallback_n": int(fallback[test].sum()),
            "mae_mw": float(np.abs(actual - median).mean()),
            "baseline_mae_mw": float(np.abs(actual - base).mean()),
            "high_load_n": int(heavy.sum()), "high_cutoff_mw": high_cutoff,
            "predicted_high_load_n": int(predicted_heavy.sum()),
            "first_target_utc": str(start[test].min()), "last_target_utc": str(start[test].max()),
        }
        for method, lwr, upr in [
            ("fixed", median - fixed, median + fixed), ("quantile", low, high), ("calibrated", lo, hi)
        ]:
            covered = (lwr <= actual) & (actual <= upr)
            metrics.append({
                **common, "method": method, **interval_metrics(actual, lwr, upr),
                "high_load_coverage": float(covered[heavy].mean()) if heavy.any() else np.nan,
                "predicted_high_load_coverage": (
                    float(covered[predicted_heavy].mean()) if predicted_heavy.any() else np.nan
                ),
            })
    return metrics, predictions


def run(input_path: Path, extra: Path | None = None) -> None:
    demand = load_demand(input_path, extra)
    metrics, predictions = [], []
    with threadpool_limits(limits=2):
        for steps in HORIZON_STEPS:
            scores, rows = run_horizon(demand, steps)
            metrics.extend(scores)
            predictions.extend(rows)
    if not predictions:
        raise ValueError("No held-out target periods in input")
    PATHS.create()
    pd.DataFrame(metrics).to_csv(PATHS.reports / "demand_v2_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        PATHS.processed / "demand_v2_predictions.csv.gz", index=False, float_format="%.6f",
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-demand", "--input", dest="input", type=Path,
        default=PATHS.root / "data/snapshots/uni_demand_2023_2025.csv.gz",
        help="Base half-hourly timestamp_utc,demand_mw CSV (gzip accepted)",
    )
    parser.add_argument("--extra-demand", type=Path, help="Later half-hourly timestamp_utc,demand_mw CSV")
    args = parser.parse_args()
    run(args.input, args.extra_demand)
