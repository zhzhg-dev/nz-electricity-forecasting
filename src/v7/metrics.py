"""Paired historical comparisons. Every time grouping uses the target, not issue, clock."""
from functools import lru_cache

import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, ZONE
from src.v5 import weather
from src.v7.intervals import masks


@lru_cache(maxsize=12)
def _draws(n, span):
    rng = np.random.default_rng(20261214)
    starts = rng.integers(n, size=(2000, (n+span-1)//span, 1))
    return ((starts+np.arange(span)) % n).reshape(2000, -1)[:, :n].astype(np.int32)


def paired(targets, delta):
    """Slot-weighted resampling in whole calendar blocks, plus a date-balanced contrast."""
    by_day = pd.Series(delta, index=targets.tz_convert(ZONE).normalize()).groupby(level=0)
    days = by_day.agg(["sum", "size"])
    grid = pd.date_range(days.index[0], days.index[-1], freq="D")
    total, count = days.reindex(grid, fill_value=0).to_numpy().T
    result = dict(dates=len(days), lower_days=(days["sum"] < 0).sum(),
                  equal_date_mw=by_day.mean().mean())
    for span in (7, 14):
        idx = _draws(len(grid), span)
        means = total[idx].sum(axis=1) / count[idx].sum(axis=1)
        result[f"lo_{span}d"], result[f"hi_{span}d"] = np.quantile(means, [.025, .975])
    return result


def points(frame, slots, contrasts):
    targets = frame.index + 12*SLOT
    if (not targets.is_unique or not targets.is_monotonic_increasing
            or not np.isfinite(frame.to_numpy()).all()):
        raise ValueError("invalid paired panel")
    rows = []
    for period, m in masks(targets).items():
        y = frame.actual_mw.to_numpy()[m]
        high = y >= weather.THRESHOLD
        for name, ref in contrasts:
            err = frame[name].to_numpy()[m]-y
            ref_loss = abs(frame[ref].to_numpy()[m]-y)
            delta = abs(err)-ref_loss
            rows.append(dict(delay_slots=slots, period=period, n=len(y), model=name, reference=ref,
                             mae_mw=abs(err).mean(), reference_mae_mw=ref_loss.mean(),
                             rmse_mw=np.mean(err**2)**.5, bias_mw=err.mean(), delta_mw=delta.mean(),
                             high_n=high.sum(), high_mae_mw=abs(err[high]).mean() if high.any() else None,
                             high_bias_mw=err[high].mean() if high.any() else None,
                             **paired(targets[m], delta)))
    return pd.DataFrame(rows)

def by_month(frame, slots):
    local = (frame.index + 12*SLOT).tz_convert(ZONE)
    y = frame.actual_mw
    errors = frame.drop(columns=["actual_mw", "weight"], errors="ignore").sub(y, axis=0).abs()
    months = errors.groupby(local.month).mean().rename_axis("target_month").reset_index()
    months["n"] = y.groupby(local.month).size().to_numpy()
    return months.melt(id_vars=["target_month", "n"], var_name="model",
                       value_name="mae_mw").assign(delay_slots=slots)


def warnings(frame, arms, demand, slots):
    """The preceding real target is used for scoring episode starts only."""
    target = frame.index + 12*SLOT
    previous = demand.loc[target-SLOT].to_numpy()
    if not np.isfinite(previous).all():
        raise ValueError("unknown previous state")
    high = frame.actual_mw.to_numpy() >= weather.THRESHOLD
    starts = high & (previous < weather.THRESHOLD)
    rows = []
    for key in weather.LAGS:
        if not arms[key].index.equals(frame.index):
            raise ValueError("misaligned risk")
        risk = arms[key].risk.to_numpy()
        if not np.isfinite(risk).all() or not ((0 <= risk) & (risk <= 1)).all():
            raise ValueError("invalid risk")
        alert = risk >= weather.ALARM
        for period, mask in masks(target).items():
            if not mask.any():
                continue
            fp = (mask & alert & ~high).sum()
            fn = (mask & ~alert & high).sum()
            rows.append(dict(delay_slots=slots, model=key, period=period, n=mask.sum(),
                             high_n=(mask & high).sum(), starts=(mask & starts).sum(),
                             caught=(mask & starts & alert).sum(), false=fp, missed=fn,
                             loss_4to1=4*fn+fp, brier=np.mean((risk[mask]-high[mask])**2)))
    return pd.DataFrame(rows)
