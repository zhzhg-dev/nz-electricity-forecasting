"""Locked neural/tree comparison. Keep the original v2 replay untouched."""
from __future__ import annotations

import hashlib
import json
from bisect import bisect_left, insort
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import PATHS
from src.models.demand_v2 import (HORIZON_STEPS, SLOT, ZONE, boundary, interval_metrics,
                                  read_series, run_horizon)
from src.models.neural_challenger import neural_forecasts

DATES = {"Jan–Oct 2026": ("2026-01-01", "2026-11-01"),
         "Nov 2026": ("2026-11-01", "2026-12-01")}
SOURCES = ("uni_demand_2023_2025", "uni_demand_2026_jan_oct", "uni_demand_2026_nov")


def history(directory: Path) -> pd.Series:
    pieces = []
    for name in SOURCES:
        path = directory / f"{name}.csv.gz"
        receipt = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        if (hashlib.sha256(path.read_bytes()).hexdigest() != receipt["sha256"]
                or receipt["region"] != "UNI" or receipt["unit"] != "MW"):
            raise ValueError(f"Snapshot checksum or series mismatch: {name}")
        pieces.append(read_series(path))
    demand = pd.concat(pieces)
    grid = pd.date_range(boundary("2023-01-01"), boundary("2026-12-01"), freq=SLOT, inclusive="left")
    if not demand.index.equals(grid):
        raise ValueError("Incomplete or overlapping issue-time grid")
    return demand


def neural_weight(rows: pd.DataFrame) -> float:
    valid = rows.loc[(rows.issue_utc >= boundary("2025-07-01")) &
                     (rows.target_end_utc <= boundary("2025-12-01"))]
    if valid.empty:
        raise ValueError("No selection data")
    weights = np.arange(21) / 20
    correction = (valid.neural_mw - valid.tree_mw).to_numpy()
    errors = (valid.actual_mw - valid.tree_mw).to_numpy()[:, None] - correction[:, None] * weights
    return float(weights[np.abs(errors).mean(axis=0).argmin()])


def rolling_radius(issues, ends, errors, scale, *, min_count=336):
    """Quantile of *matured* absolute errors in (issue - 28d, issue], allowing gaps."""
    issues, ends = pd.DatetimeIndex(issues), pd.DatetimeIndex(ends)
    if not (issues.is_monotonic_increasing and issues.is_unique and ends.is_monotonic_increasing
            and (ends > issues).all()):
        raise ValueError("Require ordered forecasts and later target ends")
    scale = np.asarray(scale, dtype=float)
    scores = np.abs(np.asarray(errors)) / scale
    if not np.isfinite(scores).all() or (scale <= 0).any() or not np.isfinite(scale).all():
        raise ValueError("Invalid scale or residual")
    right = ends.searchsorted(issues, side="right")
    left = ends.searchsorted(issues - pd.Timedelta(days=28), side="right")
    radius = np.full(len(issues), np.nan)
    window = []
    a = b = 0
    for i, (low, high) in enumerate(zip(left, right)):
        while b < high:
            insort(window, scores[b])
            b += 1
        while a < low:
            window.pop(bisect_left(window, scores[a]))
            a += 1
        n = len(window)
        if n >= min_count:
            rank = min(n, (9 * (n + 1) + 9) // 10)
            radius[i] = scale[i] * window[rank - 1]
    return radius, right - left


def block_bounds(days, delta):
    """Paired, slot-weighted resampling of seven-day circular calendar blocks."""
    day = pd.DatetimeIndex(days).tz_convert(ZONE).normalize()
    grouped = pd.Series(np.asarray(delta), index=day).groupby(level=0).agg(["sum", "size"])
    grid = pd.date_range(day.min(), day.max(), freq="D")
    grouped = grouped.reindex(grid, fill_value=0)
    n = len(grouped)
    rng = np.random.default_rng(20261214)
    starts = rng.integers(n, size=(2000, (n + 6) // 7, 1))
    sample = ((starts + np.arange(7)) % n).reshape(2000, -1)[:, :n]
    means = grouped["sum"].to_numpy()[sample].sum(1) / grouped["size"].to_numpy()[sample].sum(1)
    return np.quantile(means, [0.025, 0.975])


def summarize(frame: pd.DataFrame, cutoff: float, *, uncertainty: bool) -> dict:
    y = frame.actual_mw.to_numpy()
    result = {"n": len(frame), "high_n": int((y >= cutoff).sum())}
    losses = {}
    for key in ("baseline", "tree", "neural", "blend"):
        err = frame[key + "_mw"].to_numpy() - y
        losses[key] = np.abs(err)
        result[key + "_mae"] = losses[key].mean()
    for key in ("tree", "rolling", "blend"):
        lo = frame[key + "_lower"].to_numpy()
        hi = frame[key + "_upper"].to_numpy()
        stats = interval_metrics(y, lo, hi)
        if result["high_n"]:
            stats["high_coverage"] = ((y >= lo) & (y <= hi))[y >= cutoff].mean()
        result.update({key + "_" + name: value for name, value in stats.items()})
    delta = losses["blend"] - losses["tree"]
    result["mae_delta"] = delta.mean()
    if uncertainty:
        result["delta_lo"], result["delta_hi"] = block_bounds(frame.target_start_utc, delta)
    return result


def compare(tree: pd.DataFrame, neural: pd.Series):
    frame = tree.rename(columns={"prediction_mw": "tree_mw", "lower_mw": "tree_lower",
                                 "upper_mw": "tree_upper"}).copy()
    frame["neural_mw"] = neural.reindex(frame.issue_utc).to_numpy()
    if not np.isfinite(frame.neural_mw).all():
        raise ValueError("Missing neural prediction on matched rows")
    weight = neural_weight(frame)
    frame = frame.loc[frame.issue_utc >= boundary("2025-12-01")].copy()
    frame["blend_mw"] = frame.tree_mw + weight * (frame.neural_mw - frame.tree_mw)
    scale = ((frame.tree_upper - frame.tree_lower) / 2).clip(lower=1.)
    for method, center in (("rolling", "tree_mw"), ("blend", "blend_mw")):
        radius, counts = rolling_radius(frame.issue_utc, frame.target_end_utc,
                                        frame[center] - frame.actual_mw, scale)
        frame[method + "_lower"] = frame[center] - radius
        frame[method + "_upper"] = frame[center] + radius
        frame["calibration_count"] = counts
    return frame, weight


def run():
    demand = history(PATHS.root / "data/snapshots")
    neural = neural_forecasts(demand)
    predictions, summary, months = [], [], []
    with threadpool_limits(limits=2):
        for steps in HORIZON_STEPS:
            original, rows = run_horizon(demand, steps)
            cutoff = original[0]["high_cutoff_mw"]
            ready, weight = compare(pd.concat(rows, ignore_index=True), neural[steps])
            for label, (first, stop) in DATES.items():
                start, end = boundary(first), boundary(stop)
                f = ready.loc[(ready.issue_utc >= start) & (ready.target_end_utc <= end)].copy()
                eligible = demand.loc[(demand.index >= start + steps * SLOT)
                                      & (demand.index < end)].notna().sum()
                if f.empty or len(f) != eligible or f.isna().any().any():
                    raise ValueError(f"Incomplete matched cohort: {label}, {steps}")
                f["split"] = label
                predictions.append(f)
                meta = {"split": label, "horizon_hours": steps / 2, "weight": weight,
                        "high_cutoff_mw": cutoff}
                summary.append({**meta, **summarize(f, cutoff, uncertainty=True)})
                group = f.target_start_utc.dt.tz_convert(ZONE).dt.strftime("%Y-%m")
                for month, part in f.groupby(group):
                    months.append({**meta, "month": month, **summarize(part, cutoff, uncertainty=False)})
    PATHS.create()
    pd.DataFrame(summary).to_csv(PATHS.reports / "forward_metrics.csv", index=False, float_format="%.8f")
    pd.DataFrame(months).to_csv(PATHS.reports / "forward_monthly.csv", index=False, float_format="%.8f")
    pd.concat(predictions).to_csv(PATHS.processed / "forward_predictions.csv.gz", index=False,
                                  float_format="%.6f", lineterminator="\n",
                                  compression={"method": "gzip", "mtime": 0, "compresslevel": 6})


if __name__ == "__main__":
    run()
