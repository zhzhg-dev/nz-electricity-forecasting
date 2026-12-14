"""Simulate delayed observations on November 2026 UNI issues, without updating the models."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import PATHS
from src.models.demand_v2 import HORIZON_STEPS, SLOT, boundary, features
from src.models.forward import block_bounds, history
from src.models.neural_challenger import examples
from src.models.registry import HISTORY, fit, predict

DELAYS = (0, 1, 5, 7)
START, STOP = boundary("2026-11-01"), boundary("2026-12-01")


def masked_inputs(demand, issues, missing):
    """Batch equivalent of masking the trailing k slots of each request, independently.

    Only simulate otherwise complete feeds. For k <= 7, every day/week analogue
    is unchanged: even the nearest past-day ramp references a lag of >= 36.
    """
    if missing not in DELAYS or issues.empty or not issues.is_monotonic_increasing:
        raise ValueError("Unsupported delay or issue grid")
    grid = pd.date_range(issues[0] - HISTORY * SLOT, issues[-1], freq=SLOT)
    loads = demand.reindex(grid)
    if not np.isfinite(loads.iloc[:-1]).all():
        raise ValueError("Latency simulation requires otherwise complete history")
    loads.iloc[-1] = np.nan
    neural, anchors, _ = examples(loads)
    neural, anchors = neural.loc[issues].copy(), anchors.loc[issues].copy()
    trees = {h: features(loads, h)[0].loc[issues].copy() for h in HORIZON_STEPS}
    if missing:
        for lag in (1, 2, 3, 4, 7):
            if lag <= missing:
                neural[f"lag_{lag}"] = np.nan
                for x in trees.values():
                    x[f"load_lag_{lag}"] = np.nan
        neural.loc[:, neural.columns.str.startswith("change_")] = np.nan
        for width in (6, 48, 336):
            available = width - missing
            mean = (loads.shift(missing + 1).rolling(available).mean().loc[issues]
                    if available >= width // 2 else np.nan)
            neural[f"mean_{width}"] = mean
            for x in trees.values():
                x[f"load_mean_{width}"] = mean
        for h, x in trees.items():
            x["load_count_48"] = float(48 - missing)
            x["last_change"] = np.nan
            # Missing latest MW triggers the existing median-of-weekly-slots fallback.
            weekly = [loads.shift(336 * w - h).loc[issues] for w in range(1, 5)]
            anchors[h] = x["baseline_mw"] = pd.concat(weekly, axis=1).median(axis=1)
            neural[f"ramp_{h}"] = np.nan
    return neural, anchors, trees


def forecast(bundle, demand, issues, missing):
    neural, anchors, trees = masked_inputs(demand, issues, missing)
    model = bundle["neural"]
    inputs = model["x_scale"].transform(model["impute"].transform(neural))
    corrections = [model["y_scale"].inverse_transform(m.predict(inputs)) for m in model["members"]]
    residual = anchors + np.mean(corrections, axis=0)
    result = {}
    last_lag = missing + 1
    latest = demand.loc[issues - last_lag * SLOT].to_numpy()
    for h, x in trees.items():
        tree = bundle["trees"][h].predict(x)
        blend = tree + bundle["weights"][h] * (residual[h].to_numpy() - tree)
        # Keep every fallback within the same 1,345-slot service payload. The
        # fourth prior week's ramp origin falls outside it when missing > 0.
        targets = [demand.loc[issues + (h - w * 336) * SLOT].to_numpy() for w in range(1, 5)]
        origins = [demand.loc[issues - (last_lag + w * 336) * SLOT].to_numpy() for w in range(1, 4)]
        ramp = latest + np.mean(np.array(targets[:3]) - np.array(origins), axis=0)
        result[h] = pd.DataFrame({
            "blend": blend, "tree": tree, "persistence": latest,
            "seasonal": np.median(targets, axis=0), "lag_ramp": ramp,
        }, index=issues)
    return result


def verify_service(bundle, demand, forecasts, issue, missing):
    """Check the optimized matrix computation against an actual registry request."""
    request = demand.loc[issue - HISTORY * SLOT:issue - SLOT].copy()
    if missing:
        request.iloc[-missing:] = np.nan
    for prediction in predict(bundle, request, delayed=bool(missing)):
        h = int(prediction["horizon_hours"] * 2)
        row = forecasts[h].loc[issue]
        np.testing.assert_allclose(
            [row.tree, row.blend], [prediction["tree_mw"], prediction["blend_mw"]],
            atol=1e-6, rtol=0,
        )
        if missing:
            np.testing.assert_allclose(row.seasonal, prediction["baseline_mw"], atol=1e-6, rtol=0)


def run():
    demand = history(PATHS.root / "data/snapshots")
    issues = pd.date_range(START, STOP - 2 * SLOT, freq=SLOT)
    release = pd.read_csv(
        PATHS.processed / "forward_predictions.csv.gz",
        usecols=["split", "issue_utc", "horizon_hours", "actual_mw", "tree_mw", "blend_mw"],
        parse_dates=["issue_utc"],
    )
    november = release[release.split == "Nov 2026"]
    bundle = fit()
    summary, prompt = [], {}
    with threadpool_limits(limits=1):
        for missing in DELAYS:
            forecasts = forecast(bundle, demand, issues, missing)
            for check in (issues[0], issues[len(issues) // 2], issues[-1]):
                verify_service(bundle, demand, forecasts, check, missing)
            for h, frame in forecasts.items():
                f = frame.loc[issues + (h + 1) * SLOT <= STOP]
                released = november[november.horizon_hours == h / 2].sort_values("issue_utc")
                if not f.index.equals(pd.DatetimeIndex(released.issue_utc)):
                    raise ValueError("Unmatched forward issues")
                target = f.index + h * SLOT
                actual = demand.loc[target].to_numpy()
                np.testing.assert_allclose(released.actual_mw, actual, atol=1e-6, rtol=0)
                errors = f.sub(actual, axis=0).abs()
                if not np.isfinite(errors.to_numpy()).all():
                    raise ValueError("Non-finite forecast")
                if not missing:
                    np.testing.assert_allclose(
                        f[["tree", "blend"]], released[["tree_mw", "blend_mw"]],
                        atol=1e-5, rtol=0,
                    )
                    prompt[h] = errors.blend
                delta = errors.blend - prompt[h]
                low, high = block_bounds(target, delta)
                summary.append({
                    "horizon_hours": h / 2, "missing_slots": missing, "n": len(f),
                    **{name + "_mae": errors[name].mean() for name in errors.columns},
                    "served_mae": errors["seasonal" if missing else "blend"].mean(),
                    "delta": delta.mean(), "delta_lo": low, "delta_hi": high,
                })
    table = pd.DataFrame(summary)
    table.to_csv(PATHS.reports / "lag_study.csv", index=False, float_format="%.8f")
    print(table.to_string(index=False))


if __name__ == "__main__":
    run()
