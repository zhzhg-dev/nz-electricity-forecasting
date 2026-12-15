"""Point-in-time inputs for the delayed UNI sequence benchmark; no torch required."""
from __future__ import annotations

from dataclasses import dataclass

import holidays
import numpy as np
import pandas as pd

from src.models.demand_v2 import HORIZON_STEPS, SLOT, ZONE, boundary
from src.models.forward import DATES
from src.models.neural_challenger import FIT_END

DELAYS = (0, 1, 5, 7)
LOOKBACK = 336
HISTORY = 4 * LOOKBACK + 1
LEADS = np.asarray(HORIZON_STEPS)
TUNE_END = boundary("2025-07-01")


def origins(demand, first, stop):
    """Require four *observed* responses, all matured by stop. Never fill labels."""
    i = np.arange(HISTORY, len(demand) - LEADS.max())
    t = demand.index[i]
    valid = (t >= first) & (t + (LEADS.max() + 1) * SLOT <= stop)
    complete = np.isfinite(demand.to_numpy()[i[:, None] + LEADS]).all(axis=1)
    return i[valid & complete]


def calendar(t):
    local = t.tz_convert(ZONE)
    days = holidays.country_holidays("NZ", years=sorted(set(local.year)))
    hour = 2 * np.pi * (local.hour + local.minute / 60) / 24
    year = 2 * np.pi * local.dayofyear / 365.25
    week = 2 * np.pi * local.dayofweek / 7
    return np.column_stack([
        np.sin(hour), np.cos(hour), np.sin(year), np.cos(year), np.sin(week), np.cos(week),
        local.dayofweek >= 5, [int(day in days) for day in local.date],
    ])


@dataclass
class Inputs:
    past: np.ndarray
    known: np.ndarray
    anchor: np.ndarray
    seasonal: np.ndarray


def inputs(raw, clock, issue, delay):
    """Address only [issue-1345, issue-delay) for measured features.

    raw is the unfilled UTC series; clock contains calendar values only.
    Target times may extend past the available readings.
    """
    raw = np.asarray(raw)
    # A three-week origin plus this bound cannot cross the 1,345-slot payload.
    load = pd.Series(raw).ffill(limit=LOOKBACK - max(DELAYS)).to_numpy()
    issue, delay = np.asarray(issue), np.asarray(delay)
    if (issue.ndim != 1 or not np.issubdtype(issue.dtype, np.integer) or not len(issue)
            or np.any(issue < HISTORY) or np.any(issue > len(load))
            or not np.issubdtype(delay.dtype, np.integer) or not np.isin(delay, DELAYS).all()
            or (delay.ndim and delay.shape != issue.shape)):
        raise ValueError("Invalid delay, issue or insufficient history")
    last = issue - 1 - delay
    y = load[last, None]
    target = issue[:, None] + LEADS
    weekly = load[target[..., None] - LOOKBACK * np.arange(1, 5)]
    origin = load[last[:, None] - LOOKBACK * np.arange(1, 4)]
    ramps = weekly[:, :, :3] - origin[:, None, :]
    # Preserve V3's skip-missing weekly median even when a December analogue is absent.
    seasonal = np.nanmedian(raw[target[..., None] - LOOKBACK * np.arange(1, 5)], axis=2)
    anchor = y + ramps.mean(axis=2)
    offset = np.where(LEADS < 48, 48, 96)
    day = load[target - offset] - load[last[:, None] - offset]
    past = np.lib.stride_tricks.sliding_window_view(load, LOOKBACK)[last - LOOKBACK + 1]
    recent = np.column_stack([
        (y - 1500) / 400, (issue - last - 1) / 7,
        (y - load[last - 1, None]) / 70, (y - load[last - 6, None]) / 300,
        (y - load[last - 48, None]) / 200, (y - origin.mean(axis=1, keepdims=True)) / 150,
        clock[last, -2:],
    ])
    known = np.concatenate([
        clock[target], np.broadcast_to(recent[:, None, :], (*target.shape, recent.shape[1])),
        np.stack([
            np.broadcast_to(LEADS / 48, target.shape), (anchor - y) / 300, day / 300,
            (y + day - anchor) / 100, (seasonal - anchor) / 100,
            (weekly[:, :, 0] - anchor) / 150, ramps.std(axis=2) / 100,
        ], axis=2),
    ], axis=2)
    if not np.isfinite(known).all() or not np.isfinite(past).all():
        raise ValueError("Non-finite inputs")
    return Inputs(((past - 1500) / 400).astype("f4"), known.astype("f4"), anchor, seasonal)


def cohort(demand, rows):
    """Align all released keys independently of the evaluation outcomes."""
    parts = []
    for split, (start, stop) in DATES.items():
        for j, h in enumerate(HORIZON_STEPS):
            f = rows[(rows.split == split) & (rows.horizon_hours == h / 2)].sort_values("issue_utc")
            t = pd.date_range(boundary(start), boundary(stop) - (h + 1) * SLOT, freq=SLOT)
            target = t + h * SLOT
            if (not t.equals(pd.DatetimeIndex(f.issue_utc))
                    or not target.equals(pd.DatetimeIndex(f.target_start_utc))
                    or not (target + SLOT).equals(pd.DatetimeIndex(f.target_end_utc))
                    or not np.allclose(demand.loc[target], f.actual_mw, atol=1e-6, rtol=0)
                    or not np.isfinite(f.blend_mw).all()):
                raise ValueError(f"Forward cohort mismatch: {split}, {h}")
            parts.append(f.assign(lead=j))
    out = pd.concat(parts, ignore_index=True)
    if len(out) != len(rows):
        raise ValueError("Unexpected release rows")
    issues, out["row"] = np.unique(demand.index.get_indexer(out.issue_utc), return_inverse=True)
    start = issues.min() - max(DELAYS) - 1
    if issues.min() < HISTORY or demand.iloc[start:issues.max()].isna().any():
        raise ValueError("Require complete recent tails for the delay simulation")
    return issues, out


def splits(demand):
    return (origins(demand, demand.index[0], FIT_END), origins(demand, FIT_END, TUNE_END))
