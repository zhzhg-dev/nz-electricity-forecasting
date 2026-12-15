"""Post-hoc, matched V3 tree-only comparator. Reuses the frozen registry recipe."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import PATHS
from src.models.demand_v2 import HORIZON_STEPS, SLOT, ZONE, features
from src.models.forward import block_bounds, history
from src.models.lag_study import forecast
from src.models.registry import HISTORY, fit, predict
from src.models.v4_deep_data import DELAYS, cohort

KEY = ["issue_utc", "horizon_hours", "delay_slots"]


def delayed_features(raw, issues, h, delay):
    """Mask each tail separately. Retain gaps, weekly counts and original tree NaNs."""
    if delay not in DELAYS or issues.empty:
        raise ValueError("Invalid delay or issues")
    x = features(raw, h)[0].loc[issues].copy()
    if not delay:
        return x
    for lag in (1, 2, 3, 4, 7):
        if lag <= delay:
            x[f"load_lag_{lag}"] = np.nan
    available = raw.shift(delay + 1)
    for width in (6, 48, 336):
        kept = width - delay
        x[f"load_mean_{width}"] = (
            available.rolling(kept, min_periods=width // 2).mean().loc[issues]
            if kept >= width // 2 else np.nan
        )
    x["load_count_48"] = available.rolling(48 - delay, min_periods=1).count().loc[issues]
    x["last_change"] = np.nan
    # A missing latest reading invalidates the ramp but not the weekly differences
    # count. All shifted weekly pairs stay outside the masked tail.
    weekly = [raw.shift(336 * w - h).loc[issues] for w in range(1, 5)]
    x["baseline_mw"] = pd.concat(weekly, axis=1).median(axis=1)
    return x


def tree_predictions(bundle, demand, issues, checks, delay):
    """Compare the vectorized implementation to real requests and November replay."""
    raw = demand.loc[issues[0] - HISTORY * SLOT:issues[-1]]
    estimates = pd.DataFrame({
        h: bundle["trees"][h].predict(delayed_features(raw, issues, h, delay))
        for h in HORIZON_STEPS
    }, index=issues)
    for issue in checks:
        request = raw.loc[issue - HISTORY * SLOT:issue - SLOT].copy()
        if delay:
            request.iloc[-delay:] = np.nan
        result = predict(bundle, request, delayed=True)
        np.testing.assert_allclose(
            estimates.loc[issue], [p["tree_mw"] for p in result], rtol=0, atol=1e-6
        )
    november = issues[issues.tz_convert(ZONE).month == 11]
    reference = forecast(bundle, demand, november, delay)
    for h in HORIZON_STEPS:
        np.testing.assert_allclose(estimates.loc[november, h], reference[h].tree, rtol=0, atol=1e-6)
    return estimates.to_numpy()


def summarize(rows):
    summary = []
    for key, part in rows.groupby(["split", "horizon_hours", "delay_slots"], sort=False):
        period, hours, d = key
        record = {"split": period, "horizon_hours": hours, "delay_slots": d, "n": len(part)}
        tree = (part.tree_mw - part.actual_mw).abs()
        record["tree_mae"] = tree.mean()
        for model in ("nhits", "patchtst"):
            err = (part[model + "_mw"] - part.actual_mw).abs()
            diff = err - tree
            lo, hi = block_bounds(part.target_start_utc, diff)
            record.update({model + "_mae": err.mean(), model + "_delta": diff.mean(),
                           model + "_lo": lo, model + "_hi": hi})
        summary.append(record)
    return pd.DataFrame(summary)


def run():
    series = history(PATHS.root / "data/snapshots")
    dates = ["issue_utc", "target_start_utc", "target_end_utc"]
    release = pd.read_csv(PATHS.processed / "forward_predictions.csv.gz", parse_dates=dates,
                          usecols=[*dates, "split", "horizon_hours", "actual_mw", "blend_mw",
                                   "tree_mw"])
    ii, base = cohort(series, release)
    issues = series.index[ii]
    # Include every issue where a missing historical weekly target or origin could
    # change an input, plus the first/last issue and an interior control.
    window = series.loc[issues[0] - HISTORY * SLOT:issues[-1]]
    missing = window[window.isna()].index
    checks = set(issues[[0, len(issues) // 2, -1]])
    for t in missing:
        for week in range(1, 5):
            for h in (*HORIZON_STEPS, -1):
                issue = t + (336 * week - h) * SLOT
                if issue in issues:
                    checks.add(issue)
    with threadpool_limits(limits=1):
        bundle = fit()
        parts = []
        for d in DELAYS:
            tree = tree_predictions(bundle, series, issues, sorted(checks), d)
            values = tree[base.row.to_numpy(), base.lead.to_numpy()]
            if not d:
                np.testing.assert_allclose(values, base.tree_mw, rtol=0, atol=1e-5)
            parts.append(base.assign(delay_slots=d, tree_mw=values.round(6)))
            print(f"Verified {len(base)} forecasts at delay {d}", flush=True)

    rows = pd.concat(parts, ignore_index=True)
    out = PATHS.reports
    deep = pd.read_csv(
        out / "v4_deep_predictions.csv.gz", parse_dates=["issue_utc"],
        usecols=["issue_utc", "horizon_hours", "missing_slots", "nhits_mw", "patchtst_mw"],
    ).rename(columns={"missing_slots": "delay_slots"})
    paired = rows.merge(deep, on=KEY, how="outer", validate="one_to_one")
    if paired.isna().any().any() or not np.isfinite(paired.tree_mw).all():
        raise ValueError("Non-finite or unmatched tree predictions")
    rows[KEY + ["tree_mw"]].to_csv(
        out / "v4_tree_predictions.csv.gz", index=False, float_format="%.6f",
        lineterminator="\n", compression={"method": "gzip", "mtime": 0},
    )
    scores = summarize(paired)
    scores.to_csv(out / "v4_deep_tree.csv", index=False, float_format="%.8f")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    run()
