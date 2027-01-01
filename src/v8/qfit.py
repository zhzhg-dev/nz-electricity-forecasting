"""UNI V8 monthly expanding-window residual quantiles on shared weather support."""
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, ZONE
from src.v7 import quantiles
from src.v8 import weather

ARMS = ("Q001", "Q100", "Q101", "Q010", "Q011", "Q000", "Q111", "Q110")
STRESS = ("Q100", "Q101")
MIN_TRAIN = 1344
MIN_DAYS = 28


def _inputs(direct, features, wx, arms):
    """Require exact positional alignment before conversion to CatBoost arrays."""
    matrices = {}
    for key in dict.fromkeys("D" + arm[1:3] for arm in arms):
        x = features[key]
        if (not x.index.equals(direct.index) or not x.columns.is_unique
                or "base" not in x or not x.columns.intersection(wx.columns).empty):
            raise ValueError(f"Invalid or misaligned {key} feature panel")
        base = direct[key].to_numpy(dtype=float)
        values = x.to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.allclose(x["base"], base):
            raise ValueError(f"Nonfinite inputs or mismatched {key} base")
        matrices[key] = (base, values)
    return matrices


def _predict(x, y, base, train, test):
    raw = quantiles._fit_predict(x[train], y[train] - base[train], x[test])
    if raw.shape != (test.sum(), 3) or not np.isfinite(raw).all():
        raise ValueError("Invalid MultiQuantile output")
    crossings = (np.diff(raw, axis=1) < 0).any(axis=1).sum()
    return np.maximum(0., base[test, None] + np.sort(raw, axis=1)), int(crossings)


def fit(panel, features, archive, lag, *, progress=False):
    """Return every scheduled row (including fallbacks) and one audit row per arm/month.

    D forecasts and their features must already be out of time. W=0 drops weather
    columns only; its train and test rows remain identical to the W=1 arm.
    """
    if lag not in (8, 12):
        raise ValueError("Expected an 8 h or 12 h weather lag")
    arms = ARMS if lag == 8 else STRESS
    issues = panel.index
    _, wx = weather.match(archive, issues, lag)
    if not wx.index.equals(issues):
        raise ValueError("Misaligned weather panel")
    if not pd.DatetimeIndex(panel["target_utc"]).equals(issues + 12 * SLOT):
        raise ValueError("Expected +6 h targets")
    scored = panel["scored"].to_numpy(dtype=bool)
    periods = issues.tz_convert(ZONE).tz_localize(None).to_period("M")
    months = periods[scored].unique()
    if months.empty or not (months.year.isin([2025, 2026]) & (months.month <= 11)).all():
        raise ValueError("Expected Jan–Nov 2025/2026 issue months")

    is_direct = panel["route"].eq("direct").to_numpy(dtype=bool)
    direct = panel.loc[is_direct]
    matrices = _inputs(direct, features, wx, arms)
    y = direct["actual_mw"].to_numpy(dtype=float, na_value=np.nan)
    if (y < 0).any() or np.isinf(y).any():
        raise ValueError("Invalid demand label")
    targets = pd.DatetimeIndex(direct["target_utc"])
    ends = targets + SLOT
    temperatures = wx.to_numpy(dtype=float, na_value=np.nan)
    weather_ok = is_direct & np.isfinite(temperatures).all(axis=1)
    temperatures = temperatures[is_direct]
    available = weather_ok[is_direct]

    frame = panel.loc[scored].copy()
    frame["weather_ok"] = weather_ok[scored]
    frame["fitted"] = False
    for arm in arms:
        frame[arm + "_p05"] = np.nan
        frame[arm + "_p50"] = frame["D" + arm[1:3]].astype(float)
        frame[arm + "_p95"] = np.nan

    folds = []
    for month in months:
        cutoff = month.start_time.tz_localize(ZONE).tz_convert("UTC") - quantiles.MARGIN
        train = available & np.isfinite(y) & (ends + quantiles.LOCK <= cutoff)
        scheduled = scored & (periods == month)
        test = available & scheduled[is_direct]  # No test label gate.
        days = targets[train].tz_convert(ZONE).normalize().nunique()
        cold = train.sum() < MIN_TRAIN or days < MIN_DAYS
        last = ends[train].max()
        fit_n = 0 if cold else int(test.sum())
        if fit_n:
            frame.loc[direct.index[test], "fitted"] = True
        for position, arm in enumerate(arms, 1):
            base, x = matrices["D" + arm[1:3]]
            use_weather = arm.endswith("1")
            crossings = 0
            if fit_n:
                if use_weather:
                    x = np.column_stack((x, temperatures))
                forecast, crossings = _predict(x, y, base, train, test)
                cols = [arm + "_" + p for p in ("p05", "p50", "p95")]
                frame.loc[direct.index[test], cols] = forecast
            folds.append(dict(
                lag_hours=lag, year=month.year, month=month.month, arm=arm,
                run_order=position, features=matrices["D" + arm[1:3]][1].shape[1]
                + (temperatures.shape[1] if use_weather else 0),
                cutoff_utc=cutoff, last_target_end_utc=last, train_n=int(train.sum()),
                train_days=days, scheduled=int(scheduled.sum()), weather_n=int(test.sum()),
                fitted_n=fit_n, cold_start=bool(cold), crossings=crossings,
            ))
        if progress:
            print(f"Q lag={lag}h {month}: train={train.sum()} days={days} "
                  f"fitted={fit_n}/{scheduled.sum()} cold={cold}", flush=True)
    return frame, pd.DataFrame(folds)
