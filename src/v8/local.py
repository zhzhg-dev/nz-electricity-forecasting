"""Additional weekly features matched by Auckland civil time, never by future load."""
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, ZONE
from src.models.registry import HISTORY
from src.v6.long_gap import LEAD


def _shift(endpoint, weeks):
    """UTC displacement from a fixed-week lookup; a repeated hour prefers equal offset."""
    span = pd.Timedelta(weeks=weeks)
    elapsed = endpoint - span
    wall = endpoint.tz_convert(ZONE).tz_localize(None) - span
    first = wall.tz_localize(ZONE, ambiguous=True, nonexistent="NaT").tz_convert("UTC")
    second = wall.tz_localize(ZONE, ambiguous=False, nonexistent="NaT").tz_convert("UTC")
    # For an ambiguous wall time, only the equal-offset occurrence equals elapsed.
    unique = first == second
    matched = unique | ((first == elapsed) ^ (second == elapsed))
    selected = first.where(unique, elapsed)
    return ((selected - elapsed) / SLOT).to_numpy(dtype=int), matched


def _ramp(last, weekly, prior, default):
    change = weekly[:, :3] - prior
    count = np.isfinite(change).sum(axis=1)
    return np.where(count, last + np.nansum(change, axis=1) / count.clip(1), default)


def features(demand, issues, delay=24):
    """C arm at pre-qualified UTC issues. Drop fallback_n (audit only) before fitting.

    *_shift_slots is civil lookup UTC minus elapsed lookup UTC in half-hours.
    *_available is one only for a usable civil match. A failed match reverts
    to the fixed weekly lag; missing fixed values stay out of the aggregates.
    """
    grid = demand.index
    if (not isinstance(grid, pd.DatetimeIndex) or str(grid.tz) != "UTC" or grid.empty
            or grid.hasnans or grid[0] != grid[0].floor(SLOT)
            or not grid.equals(pd.date_range(grid[0], periods=len(grid), freq=SLOT))):
        raise ValueError("Expected a complete UTC half-hour grid")
    if (not isinstance(issues, pd.DatetimeIndex) or str(issues.tz) != "UTC"
            or not issues.is_unique or issues.hasnans or not issues.equals(issues.floor(SLOT))
            or not isinstance(delay, (int, np.integer)) or not 0 <= delay <= 36):
        raise ValueError("Invalid issues or delay")
    i = grid.searchsorted(issues)
    if (i < HISTORY).any() or (issues > grid[-1] + SLOT).any():
        raise ValueError("Issue outside available history")
    y = demand.to_numpy(dtype=float)
    j = i - 1 - delay
    last = y[j]
    if not np.isfinite(last).all():
        raise ValueError("Missing last visible load")

    columns = {}
    fallback = np.zeros(len(i), dtype=int)

    def lookup(name, pos, weeks):
        endpoints = issues + (pos - i) * SLOT
        fixed, civil = [], []
        for w in range(1, weeks + 1):
            elapsed = pos - 336*w
            shift, matched = _shift(endpoints, w)
            candidate = elapsed + shift
            inside = (candidate >= i - HISTORY) & (candidate <= j)
            chosen = np.where(matched & inside, candidate, elapsed)
            ok = matched & inside & np.isfinite(y[chosen])
            fixed.append(y[elapsed])
            civil.append(np.where(ok, y[chosen], y[elapsed]))
            columns[f"{name}{w}_shift_slots"] = np.where(ok, shift, 0)
            columns[f"{name}{w}_available"] = ok.astype(int)
            fallback[:] += ~ok
        return np.column_stack(fixed), np.column_stack(civil)

    k_fixed, k_local = lookup("k", i + LEAD, 4)
    j_fixed, j_local = lookup("j", j, 3)
    if not np.isfinite(k_fixed).any(axis=1).all():
        raise ValueError("Missing elapsed weekly anchor")
    base = np.nanmedian(k_fixed, axis=1)
    anchor = (base + _ramp(last, k_fixed, j_fixed, base)) / 2
    median = np.nanmedian(k_local, axis=1)
    ramp = _ramp(last, k_local, j_local, anchor)
    return pd.DataFrame(dict(local_median=median, local_ramp=ramp,
                             median_delta=median-anchor, ramp_delta=ramp-anchor,
                             **columns, fallback_n=fallback), index=issues)
