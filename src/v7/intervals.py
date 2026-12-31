"""Delayed-label interval calibration. Corrections are empirical, not coverage guarantees."""
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, ZONE, boundary
from src.v5 import weather

VALID = boundary("2026-04-01")
GROUP_AT = .90 * weather.THRESHOLD
MIN_GROUP = 96


def radius(misses):
    """Finite-sample 90% rank, with no shrinking for conservative intervals."""
    if len(misses) < 10 or not np.isfinite(misses).all():
        raise ValueError("missing calibration history")
    k = int(np.ceil(.9*(len(misses)+1)))-1
    return max(0., np.partition(misses, k)[k])


def adjustments(frame, actual, days, *, grouped=False):
    """Use original misses, not previously adjusted limits. Daily NZ cutoff with D+7 embargo."""
    issues = frame.index
    if (not isinstance(issues, pd.DatetimeIndex) or issues.tz is None or len(issues) == 0
            or not issues.is_unique or not issues.is_monotonic_increasing
            or not issues.equals(issues.floor(SLOT)) or days not in (28, 90)
            or not actual.index.equals(issues)):
        raise ValueError("invalid interval grid")
    q = frame[["p05", "p50", "p95"]].to_numpy(float)
    y = actual.to_numpy(float)
    if (not np.isfinite(q).all() or not np.isfinite(y).all() or (q < 0).any()
            or (y < 0).any() or (np.diff(q, axis=1) < 0).any()):
        raise ValueError("invalid intervals or labels")
    errors = np.maximum(q[:, 0]-y, y-q[:, 2])
    # The group is a prediction known at issue; real peaks are evaluation-only.
    upper = q[:, 1] >= GROUP_AT
    radius_mw = np.zeros(len(q))
    fallback = np.zeros(len(q), dtype=bool)
    ends = issues + 13*SLOT
    dates = issues.tz_convert(ZONE).normalize().tz_convert("UTC")
    for start in dates[issues >= VALID].unique():
        end = start - weather.MARGIN - weather.BUFFER
        history = (ends > end-pd.Timedelta(days=days)) & (ends <= end)
        today = dates == start
        pooled = radius(errors[history])
        radius_mw[today] = pooled
        if grouped:
            for group in (upper, ~upper):
                past = errors[history & group]
                if len(past) >= MIN_GROUP:
                    radius_mw[today & group] = radius(past)
                else:
                    fallback[today & group] = True
    return pd.DataFrame(dict(extra_mw=radius_mw, fallback=fallback), index=issues)


def masks(target):
    nz = target.tz_convert(ZONE)
    return {"all": np.ones(len(nz), dtype=bool), "morning": (nz.hour >= 6) & (nz.hour < 12),
            "winter": nz.month.isin([6, 7, 8]), "november": nz.month == 11}

def variants(frame, actual):
    """Corrections from past errors only. Guard is a post-hoc width sensitivity."""
    raw = pd.DataFrame(dict(extra_mw=0., fallback=False), index=frame.index)
    pooled = adjustments(frame, actual, 90)
    grouped = adjustments(frame, actual, 28, grouped=True)
    guard = grouped.assign(extra_mw=np.maximum(pooled.extra_mw, grouped.extra_mw))
    return {"raw": raw, "pool90": pooled, "pool28": adjustments(frame, actual, 28),
            "level28": grouped, "guard": guard}


def compare(name, frame, actual):
    """Same April–November issues for each method, no exposure to future membership."""
    rows = []
    y = actual.to_numpy()
    for method, adj in variants(frame, actual).items():
        lo = np.maximum(0., (frame.p05-adj.extra_mw).to_numpy())
        hi = (frame.p95+adj.extra_mw).to_numpy()
        hit = (y >= lo) & (y <= hi)
        score = hi-lo+20*(np.maximum(0., lo-y)+np.maximum(0., y-hi))
        target = frame.index + 12*SLOT
        groups = masks(target)
        months = target.tz_convert(ZONE).month
        groups.update({f"month_{m:02d}": months == m for m in np.unique(months)})
        for period, selector in groups.items():
            used = selector & (frame.index >= VALID)
            high = used & (y >= weather.THRESHOLD)
            if not used.any():
                continue
            rows.append(dict(model=name, calibration=method, period=period,
                             n=used.sum(), high_n=high.sum(), coverage=hit[used].mean(),
                             high_coverage=hit[high].mean() if high.any() else np.nan,
                             upper_misses=((y > hi) & used).sum(), lower_misses=((y < lo) & used).sum(),
                             width_mw=(hi-lo)[used].mean(), interval_score=score[used].mean(),
                             fallback_n=adj.fallback[used].sum()))
    return pd.DataFrame(rows)
