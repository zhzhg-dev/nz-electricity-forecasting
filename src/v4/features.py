"""Use exactly the same gathers on snapshots and a single HTTP payload."""
from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

from src.models.demand_v2 import HORIZON_STEPS, SLOT, ZONE, boundary
from src.models.registry import HISTORY


@lru_cache(maxsize=16)
def holiday_days(years):
    calendar = holidays.country_holidays("NZ", years=years)
    return np.array(list(calendar), dtype="datetime64[D]")


def design(loads, issue, lead, delay):
    """Absolute positions on a half-hour grid. All demand gathers end before issue-delay."""
    i, h, d = np.broadcast_arrays(*[np.atleast_1d(a) for a in (issue, lead, delay)])
    if (not all(np.issubdtype(a.dtype, np.integer) for a in (i, h, d))
            or (i < HISTORY).any() or (i > len(loads)).any() or (d < 0).any()
            or (d > 7).any() or not np.isin(h, HORIZON_STEPS).all()):
        raise ValueError("Invalid origin, horizon or trailing delay")
    y = loads.to_numpy(dtype=float)
    t = i + h
    j = i - d - 1
    for _ in range(7):
        j = j - np.isnan(y[j])
    d = i - j - 1
    if (d > 7).any() or not np.isfinite(y[j]).all():
        raise ValueError("Latest observation too old")
    last = y[j]
    weekly = np.stack([y[t - w*336] for w in range(1, 5)])
    if np.isnan(weekly).all(axis=0).any():
        raise ValueError("No seasonal reference")
    seasonal = np.nanmedian(weekly, axis=0)
    changes = weekly[:3] - np.stack([y[j - w*336] for w in range(1, 4)])
    ramp = last + np.nansum(changes, axis=0) / np.isfinite(changes).sum(0).clip(1)
    ramp = np.where(np.isfinite(changes).any(0), ramp, seasonal)
    day = y[j[:, None] - np.arange(48)]
    local = (loads.index[0] + pd.to_timedelta(t * 30, unit="min")).tz_convert(ZONE)
    hour = local.hour + local.minute / 60
    dates = local.tz_localize(None).to_numpy(dtype="datetime64[D]")
    x = dict(lead=h, delay=d, effective=h+d+1, last=last, seasonal=seasonal, ramp=ramp,
             profile_sd=np.nanstd(weekly, axis=0), ramp_vs_week=ramp-seasonal,
             last_vs_week=last-seasonal, mean=np.nanmean(day, axis=1),
             sd=np.nanstd(day, axis=1), missing=np.isnan(day).sum(1),
             hour=hour, weekday=local.weekday, month=local.month,
             holiday=np.isin(dates, holiday_days(tuple(int(k) for k in local.year.unique()))),
             sin=np.sin(hour * np.pi/12), cos=np.cos(hour * np.pi/12))
    for lag in (1, 2, 4, 6, 12, 48, 96, 336, 672):
        x[f"diff_{lag}"] = last - y[j - lag]
    for lag in (96, 144, 336, 672, 1008):
        x[f"analog_{lag}"] = y[t - lag] - ramp
        x[f"ramp_{lag}"] = last + y[t - lag] - y[j - lag] - ramp
    return pd.DataFrame(x, dtype=float)


def sample(loads, start, stop, seed):
    """One random artificial lag per (origin, horizon); disjoint label periods."""
    a, b = loads.index.searchsorted([boundary(start), boundary(stop)])
    i = np.repeat(np.arange(max(a, HISTORY), b), len(HORIZON_STEPS))
    h = np.resize(HORIZON_STEPS, len(i))
    keep = i + h < b
    i, h = i[keep], h[keep]
    y = loads.to_numpy()[i+h]
    d = np.random.default_rng(seed).integers(0, 8, len(i))
    count = np.r_[0, loads.isna().cumsum()]
    missing = count[i-d] - count[i-HISTORY]
    recent = count[i-d] - count[i-8]
    ok = np.isfinite(y) & (missing + d <= 12) & (recent + d < 8)
    ok &= np.isfinite(loads.to_numpy()[(i+h)[:, None] - 336*np.arange(1, 5)]).any(1)
    return design(loads, i[ok], h[ok], d[ok]), y[ok]
