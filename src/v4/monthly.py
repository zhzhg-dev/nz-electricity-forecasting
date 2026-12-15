"""Retrospective clocked monthly adaptation of a frozen panel; no base refits."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from src.models.demand_v2 import SLOT, ZONE
from src.models.forward import block_bounds
from src.v4.compare import KEY, OUT, matched

EXPERTS = {"cat": "p50", "nhits": "nhits_mw", "patch": "patchtst_mw", "policy": "policy_mw"}
WINDOW = pd.Timedelta(days=90)
BUFFER = pd.Timedelta(days=7)
MONTHS = pd.date_range("2026-05-01", "2026-12-01", freq="MS", tz=ZONE).tz_convert("UTC")


def panel(data):
    cols = KEY + ["target_start_utc", "target_end_utc", "actual_mw", *EXPERTS.values()]
    frame = data[cols].copy()
    frame["target_end_utc"] = pd.to_datetime(frame.target_end_utc, utc=True)
    if (frame.duplicated(KEY).any() or frame.isna().any().any()
            or not np.isfinite(frame[["actual_mw", *EXPERTS.values()]]).all(axis=None)
            or not (frame.issue_utc + pd.to_timedelta(frame.horizon_hours, unit="h")
                    == frame.target_start_utc).all()
            or not (frame.target_start_utc + SLOT == frame.target_end_utc).all()):
        raise ValueError("Misaligned panel or invalid forecast")
    return frame.sort_values(KEY)


def fit_weights(train):
    """Minimize a smooth MAE surrogate (1 MW scale) over the four-expert simplex."""
    errors = train[list(EXPERTS.values())].to_numpy() - train.actual_mw.to_numpy()[:, None]

    def objective(w):
        residual = errors @ w
        loss = np.sqrt(1. + residual**2)
        return loss.mean(), (residual / loss) @ errors / len(loss)

    k = len(EXPERTS)
    fit = minimize(objective, np.full(k, 1/k), jac=True, method="SLSQP",
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   bounds=[(0., 1.)] * k, options={"ftol": 1e-10, "maxiter": 150})
    if not fit.success or abs(fit.x.sum() - 1) > 1e-7 or not np.isfinite(fit.x).all():
        raise ValueError(f"Stack fit failed: {fit.message}")
    return fit.x / fit.x.sum()


def fold(group, origin, stop):
    """One lead/delay only. Windows refer to target ends, not issue timestamps."""
    cutoff = origin - BUFFER
    train = group.loc[(group.target_end_utc > cutoff - WINDOW) & (group.target_end_utc <= cutoff)]
    expected = pd.date_range(cutoff - WINDOW + SLOT, cutoff, freq=SLOT)
    if not expected.equals(pd.DatetimeIndex(train.target_end_utc)):
        raise ValueError("Require a complete 90-day mature training window")
    test = group.loc[(group.issue_utc >= origin) & (group.issue_utc < stop)]
    if test.empty or test.issue_utc.min() != origin:
        raise ValueError("Missing deployment origin")
    weights = fit_weights(train)
    forecasts = test[list(EXPERTS.values())].copy()
    forecasts.columns = list(EXPERTS)
    forecasts["stack"] = forecasts.to_numpy() @ weights
    errors = forecasts.sub(test.actual_mw, axis=0).abs()
    errors.index = pd.DatetimeIndex(test.target_start_utc)
    record = {
        "month_nz": origin.tz_convert(ZONE).strftime("%Y-%m"),
        "origin_utc": origin, "stop_exclusive_utc": stop,
        "first_target_end_utc": train.target_end_utc.iloc[0],
        "last_target_end_utc": train.target_end_utc.iloc[-1],
        "train_n": len(train), "n": len(test),
        **{f"weight_{name}": w for name, w in zip(EXPERTS, weights)},
        **{f"{name}_mae": col.mean() for name, col in errors.items()},
    }
    return record, errors


def evaluate(data):
    folds, scores = [], []
    for (h, d), g in panel(data).groupby(KEY[1:]):
        key = {"horizon_hours": h, "delay_slots": d}
        parts = []
        for origin, stop in zip(MONTHS, MONTHS[1:]):
            record, losses = fold(g, origin, stop)
            folds.append({**key, **record})
            parts.append(losses)
        errors = pd.concat(parts, verify_integrity=True)
        row = {**key, "n": len(errors), "folds": len(parts)}
        for name, values in errors.items():
            row[name + "_mae"] = values.mean()
            if name != "stack":
                delta = errors["stack"] - values
                lo, hi = block_bounds(errors.index, delta)
                row.update({name + "_delta": delta.mean(), name + "_lo": lo, name + "_hi": hi})
        scores.append(row)
    return pd.DataFrame(folds), pd.DataFrame(scores)


def run():
    with threadpool_limits(1):
        folds, scores = evaluate(matched())
    folds.to_csv(OUT / "v4_monthly_folds.csv", index=False, float_format="%.10f")
    scores.to_csv(OUT / "v4_monthly.csv", index=False, float_format="%.10f")
    for table in (folds, scores):
        print(table.loc[(table.horizon_hours == 6) & (table.delay_slots == 5)]
              .to_string(index=False))


if __name__ == "__main__":
    run()
