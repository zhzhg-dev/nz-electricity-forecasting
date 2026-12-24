"""Continuous UNI profile. Identical elapsed-slot features for replay and pilot."""
from functools import lru_cache
from io import BytesIO
import json

import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.demand_v2 import SLOT, ZONE
from src.models.registry import HISTORY, digest
from src.v4.features import holiday_days

ARTIFACT = PATHS.root / "models" / "v5_profile.npz"
LEVELS = np.array([.05, .1, .25, .5, .75, .9, .95])
FIELDS = ("p05", "p10", "p25", "p50", "p75", "p90", "p95")
PEAK = 1836
LEADS = np.arange(49)


def clock_info(loads, cutoff):
    """One planned open period is NOT a late publication."""
    if (not isinstance(loads.index, pd.DatetimeIndex) or loads.index.tz is None
            or len(loads) != HISTORY or loads.index.hasnans or cutoff.tz is None):
        raise ValueError("invalid_grid")
    issue = loads.index[-1] + SLOT
    if (cutoff.ceil(SLOT) != issue or issue.floor(SLOT) != issue
            or not loads.index.equals(pd.date_range(end=issue-SLOT, periods=HISTORY, freq=SLOT))
            or (loads < 0).any() or np.isinf(loads).any()):
        raise ValueError("invalid_history")
    valid = loads.last_valid_index()
    if valid is None:
        raise ValueError("no_readings")
    last_end = valid + SLOT
    if last_end > cutoff:
        raise ValueError("unfinished_reading")
    planned = int((issue-cutoff.floor(SLOT))/SLOT)
    tail = int((issue-last_end)/SLOT)
    internal = int(loads.isna().sum())-tail
    return dict(issue_utc=issue.isoformat(), cutoff_utc=cutoff.isoformat(),
                last_end_utc=last_end.isoformat(), planned_slots=planned,
                late_slots=tail-planned, tail_slots=tail, interior_gaps=internal,
                reading_age_min=round((cutoff-last_end).total_seconds()/60, 1))


def matrix(loads, i, h, d):
    """Integer origins i, target start i+h, latest visible index j=i-1-d."""
    return lag_features(loads, i, h, d, max_tail=12)


def lag_features(loads, i, h, d, *, max_tail):
    """Shared feature geometry; each estimator enforces its own domain."""
    i, h, d = np.broadcast_arrays(np.atleast_1d(i), np.atleast_1d(h), np.atleast_1d(d))
    if (not all(np.issubdtype(x.dtype, np.integer) for x in (i, h, d))
            or (i < HISTORY).any() or (i > len(loads)).any() or (d < 0).any()
            or not 0 <= max_tail <= 36 or (d > max_tail).any() or (h < 0).any() or (h > 48).any()):
        raise ValueError("unsupported_range")
    y = loads.to_numpy(dtype=float)
    t, j = i+h, i-1-d
    last = y[j]
    weekly = np.stack([y[t-w*336] for w in range(1, 5)])
    if np.isnan(weekly).all(0).any() or not np.isfinite(last).all():
        raise ValueError("missing_anchor")
    base = np.nanmedian(weekly, axis=0)
    changes = weekly[:3]-np.stack([y[j-w*336] for w in range(1,4)])
    count = np.isfinite(changes).sum(0)
    ramp = np.where(count, last+np.nansum(changes, 0)/count.clip(1), base)
    anchor = (ramp+base)/2
    day = y[j[:,None] - np.arange(48)]
    local = (loads.index[0] + pd.to_timedelta(t*30, unit="min")).tz_convert(ZONE)
    slot = local.hour*2 + local.minute//30
    dates = local.tz_localize(None).to_numpy(dtype="datetime64[D]")
    holidays = holiday_days(tuple(map(int, local.year.unique())))
    features = [h, d, h+d+1, last, base, ramp, ramp-base, last-base,
                np.nanstd(weekly, 0), np.nanmean(day, 1), np.nanstd(day, 1),
                slot, local.weekday, local.month, np.isin(dates, holidays),
                np.sin(slot*np.pi/24), np.cos(slot*np.pi/24)]
    for lag in (1, 2, 4, 8, 12, 24, 48, 96, 336, 672):
        features.append(last-y[j-lag])
    for lag in (96, 144, 336, 672, 1008):
        features.extend([y[t-lag]-base, last+y[t-lag]-y[j-lag]-ramp])
    return np.nan_to_num(np.column_stack(features).astype("float32"), nan=0.), anchor


def residual(model, x):
    """Portable inference for symmetric, numeric-only trees (bit 0 = root)."""
    bits = model["feature"]
    out = np.empty(len(x))
    for a in range(0, len(x), 512):
        chunk = x[a:a+512]
        leaf = np.zeros((len(chunk), len(bits)), dtype=np.uint16)
        for level in range(bits.shape[1]):
            direction = chunk[:, bits[:, level]] > model["border"][:, level]
            leaf |= direction.astype(np.uint16) << level
        values = model["leaves"][np.arange(len(bits)), leaf]
        out[a:a+512] = values.sum(1)*model["scale"] + model["bias"]
    return out


def bucket(x, point):
    # Condition only on predicted demand, never the target realization.
    return (np.searchsorted([2, 6, 12, 24, 36], x[:, 0])*12
            + np.searchsorted([1, 4, 7], x[:, 1])*3
            + np.searchsorted([1450, 1710], point))


def distribution(model, x, anchor, point=None):
    if point is None:
        point = anchor+residual(model, x)
    group = bucket(x, point)
    q = np.maximum(0., point[:,None]+model["offset"][group])
    risk = np.empty(len(x))
    for k in np.unique(group):
        scores = model["scores"][k, :int(model["size"][k])]
        mask = group == k
        rank = np.searchsorted(scores, PEAK-point[mask], side="left")
        risk[mask] = (len(scores)-rank+1)/(len(scores)+2)
    return q, risk


@lru_cache(maxsize=1)
def load(path=ARTIFACT):
    raw = path.read_bytes()
    version = digest(raw)
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if version != meta["sha256"] or meta["region"] != "UNI":
        raise ValueError("invalid_model")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        return version, dict(data)


def assess(info):
    if info["tail_slots"] > 12:
        return "blocked", "stale_readings"
    if info["interior_gaps"] > 6:
        return "blocked", "fragmented_history"
    if info["tail_slots"] >= 8:
        return "review", "long_delay"
    if info["late_slots"] or info["interior_gaps"]:
        return "delayed", "incomplete_history"
    return "ready", "current"


def forecast(loads, cutoff):
    """Pilot advisory only. Never overwrite V1, and never synthesize a missing last slot."""
    if loads.index.tz is None or cutoff.tz is None:
        raise ValueError("invalid_timestamps")
    loads, cutoff = loads.tz_convert("UTC"), cutoff.tz_convert("UTC")
    info = clock_info(loads, cutoff)
    state, reason = assess(info)
    issue = pd.Timestamp(info["issue_utc"])
    out = dict(region="UNI", unit="MW", mode="advisory", **info, status=state, reason=reason,
               risk_threshold_mw=PEAK, expires_utc=(issue+SLOT).isoformat(), forecasts=[])
    if state == "blocked":
        return out
    try:
        x, anchor = matrix(loads, HISTORY, LEADS, info["tail_slots"])
    except ValueError as exc:
        if str(exc) != "missing_anchor":
            raise
        return dict(out, status="blocked", reason="missing_anchor")
    version, model = load()
    q, risk = distribution(model, x, anchor)
    if not (np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()
            and ((risk >= 0) & (risk <= 1)).all()):
        raise ValueError("invalid_output")
    out["version"] = version
    out["forecasts"] = [
        dict(horizon_hours=k/2, target_start_utc=(issue+k*SLOT).isoformat(),
             target_end_utc=(issue+(k+1)*SLOT).isoformat(), risk=float(risk[k]),
             **dict(zip(FIELDS, row.tolist()))) for k, row in enumerate(q)]
    return out


def request_window(series, cutoff):
    if cutoff.tz is None or series.index.tz is None or series.index.has_duplicates:
        raise ValueError("invalid_timestamps")
    issue = cutoff.ceil(SLOT)
    grid = pd.date_range(end=issue-SLOT, periods=HISTORY, freq=SLOT)
    x = series.reindex(grid).astype(float)
    x.loc[x.index+SLOT > cutoff] = np.nan
    return x
