"""Historical UNI replay: fresh expanding-year fits, not a blind weather or live test."""
from catboost import CatBoostRegressor
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, ZONE, boundary
from src.models.forward import block_bounds
from src.v5.profile import PEAK
from src.v6 import long_gap_train
from src.v6.long_gap import LEAD

YEARS = (2024, 2025, 2026)
DELAY = 24  # 12 hours hidden, then predict the half-hour starting six hours after issue.
MARGIN = pd.Timedelta(minutes=5)
BUFFER = pd.Timedelta(days=7)
PARAMS = dict(loss_function="MAE", depth=7, iterations=400, learning_rate=.12,
              random_seed=241226, thread_count=3, allow_writing_files=False, verbose=False)


def _training(demand, year):
    # End at Dec 24 00:00 NZ, exclusive. Slice physically so no feature builder
    # or estimator can see test labels or the embargo, even at the first issue.
    end = f"{year-1}-12-24"
    past = demand.loc[demand.index < boundary(end)]
    issues, x, anchor, y = long_gap_train.samples(past, "2023-01-01", end, DELAY)
    cutoff = boundary(f"{year}-01-01")-MARGIN
    if not len(issues) or not issues.is_unique:
        raise ValueError("Expected nonempty unique training origins")
    latest = issues.max()+(LEAD+1)*SLOT
    if latest+BUFFER > cutoff:
        raise ValueError("Training labels have not cleared the embargo")
    return x, y-anchor, dict(train_n=len(y), fit_cutoff_utc=cutoff.isoformat(),
                             last_train_target_end_utc=latest.isoformat())


def _masks(targets):
    nz = targets.tz_convert(ZONE)
    return {"all": np.ones(len(nz), dtype=bool), "morning": (nz.hour >= 6) & (nz.hour < 12),
            "winter": nz.month.isin([6, 7, 8])}


def _fold(demand, year, predictions):
    start, end = f"{year}-01-01", f"{year}-12-01"
    features, residual, info = _training(demand, year)
    model = CatBoostRegressor(**PARAMS).fit(features, residual)
    issues, x, anchor, y = long_gap_train.samples(demand, start, end, DELAY)
    targets = issues+LEAD*SLOT
    schedule = pd.date_range(boundary(start)+LEAD*SLOT, boundary(end), freq=SLOT,
                             inclusive="left")
    if (not len(targets) or not targets.is_monotonic_increasing or not targets.is_unique
            or not targets.isin(schedule).all()):
        raise ValueError("Invalid evaluation origins")
    # No stored V6 offsets: those were calibrated using 2025 outcomes.
    pred = np.maximum(0., anchor+model.predict(x, thread_count=PARAMS["thread_count"]))
    controls = {"seasonal": x[:, 4], "ramp": x[:, 5], "anchor": anchor}
    if not all(np.isfinite(a).all() for a in (pred, y, *controls.values())):
        raise ValueError("Non-finite paired forecast or label")
    if predictions is not None:
        predictions(year, pd.Series(pred.copy(), index=issues.copy(deep=True), name="refit_mw"))
    planned = _masks(schedule)
    for period, mask in _masks(targets).items():
        if not mask.any():
            raise ValueError(f"No eligible targets in {year} {period}")
        t = targets[mask]
        high = y[mask] >= PEAK
        err = pred[mask]-y[mask]
        loss = np.abs(err)
        row = dict(year=year, period=period, scheduled=int(planned[period].sum()),
                   n=len(t), dates=t.tz_convert(ZONE).normalize().nunique(), **info,
                   mae_mw=loss.mean(), bias_mw=err.mean(), high_n=int(high.sum()),
                   high_mae_mw=loss[high].mean() if high.any() else None,
                   high_bias_mw=err[high].mean() if high.any() else None)
        for name, forecasts in controls.items():
            ref = np.abs(forecasts[mask]-y[mask])
            delta = loss-ref
            low, upper = block_bounds(t, delta)
            row[f"{name}_mae_mw"] = ref.mean()
            row[f"delta_{name}_mw"] = delta.mean()
            row[f"delta_{name}_lo_mw"] = low
            row[f"delta_{name}_hi_mw"] = upper
        yield row


def run(demand, *, predictions=None):
    """Three historical years, each scored Jan–Nov on one matched target grid.

    Inputs are retrospective half-hourly snapshots, not their release vintages.
    Deltas are model minus comparator absolute losses. The paired block ranges
    account for within-week dependence, not training or model-selection risk.
    Optional predictions(year, series) receives points indexed by UTC issue.
    """
    grid = pd.date_range(boundary("2023-01-01"), boundary("2026-12-01"),
                         freq=SLOT, inclusive="left")
    if not isinstance(demand, pd.Series) or not demand.index.equals(grid):
        raise ValueError("Expected complete UTC half-hour grid for 2023 to November 2026")
    if np.isinf(demand.to_numpy()).any() or (demand < 0).any():
        raise ValueError("Invalid demand")
    return pd.DataFrame(row for year in YEARS for row in _fold(demand, year, predictions))
