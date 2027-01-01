"""Target-day paired loss inference for the historical V8 study, not a blind test."""
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, ZONE

SEED = 80128
DRAWS = 5000


def _daily(targets, delta):
    if (not isinstance(targets, pd.DatetimeIndex) or str(targets.tz) != "UTC"
            or targets.empty or targets.hasnans or not targets.is_unique
            or not targets.is_monotonic_increasing or not targets.equals(targets.floor(SLOT))):
        raise ValueError("expected unique, ordered UTC half-hour targets")
    if isinstance(delta, pd.Series) and not delta.index.equals(targets):
        raise ValueError("misaligned paired loss index")
    losses = np.asarray(delta, dtype=float)
    if losses.shape != (len(targets),) or not np.isfinite(losses).all():
        raise ValueError("expected one finite paired loss per target")
    # Strip the zone AFTER converting: contiguous civil midnights can be 23 or 25 h apart.
    dates = targets.tz_convert(ZONE).tz_localize(None).normalize()
    return pd.Series(losses, index=dates).groupby(level=0).agg(["sum", "size"])


def _segments(daily):
    dates = daily.index
    boundary = ((dates.year[1:] != dates.year[:-1])
                | ((dates[1:]-dates[:-1]) != pd.Timedelta(days=1)))
    return np.split(daily.to_numpy(), np.flatnonzero(boundary)+1)


def _draw(segment, span, length, rng):
    """Sample full moving blocks, retaining a prefix of the final one if necessary."""
    starts = rng.integers(0, len(segment)-span+1, size=(DRAWS, (length+span-1)//span))
    widths = np.full(starts.shape[1], span)
    widths[-1] = (length-1) % span+1
    # Prefix sums avoid materialising a 5000 × dates × slots array.
    prefix = np.vstack((np.zeros(2), segment.cumsum(axis=0)))
    return (prefix[starts+widths]-prefix[starts]).sum(axis=1)


def bounds(targets, delta):
    """Slot-weighted 95% ranges for candidate minus control paired absolute losses.

    Year and uninterrupted NZ date runs are strata, not exchangeable half-hours.
    fixed_share is the fraction of original slots in runs shorter than the span.
    A run exactly as long as the block has only one possible start.
    """
    days = _daily(targets, delta)
    segments = _segments(days)
    result = dict(dates=len(days), equal_date_mw=float((days["sum"]/days["size"]).mean()))
    for span in (7, 14):
        rng = np.random.default_rng(SEED)
        totals = np.zeros((DRAWS, 2))
        fixed = 0
        for segment in segments:
            if len(segment) < span:
                totals += segment.sum(axis=0)
                fixed += segment[:, 1].sum()
            else:
                totals += _draw(segment, span, len(segment), rng)
        low, high = np.quantile(totals[:, 0]/totals[:, 1], [.025, .975])
        result[f"lo_{span}d"] = float(low)
        result[f"hi_{span}d"] = float(high)
        result[f"fixed_share_{span}d"] = float(fixed/len(targets))
    return result


def precision(targets, delta):
    """Exploratory precision scenario, not model power or promotion probability.

    Sample whole eligible historical March–November weeks with replacement,
    assuming their mix and dependence within weeks persist over a 275-day window.
    Neither changes in fitted models nor between-winter variability are simulated.
    Shift centred simulated means by a hypothetical MAE gain and measure how
    often they fall below the no-gain distribution's lower 2.5% threshold.
    """
    days = _daily(targets, delta)
    pool = days.loc[(days.index.month >= 3) & (days.index.month <= 11)]
    weeks = [np.lib.stride_tricks.sliding_window_view(s, 7, axis=0)
             for s in _segments(pool) if len(s) >= 7]
    if not weeks:
        raise ValueError("no complete March–November week")
    windows = np.concatenate(weeks)  # start × (loss sum, slot count) × day
    rng = np.random.default_rng(SEED)
    length = 275
    full, rest = divmod(length, 7)
    idx = rng.integers(len(windows), size=(DRAWS, full+1))
    totals = windows.sum(axis=2)[idx[:, :full]].sum(axis=1)
    totals += windows[:, :, :rest].sum(axis=2)[idx[:, -1]]
    noise = totals[:, 0]/totals[:, 1]
    noise -= noise.mean()
    lo, hi = np.quantile(noise, [.025, .975])
    return pd.DataFrame([
        dict(gain_mw=gain, days=length, blocks_available=len(windows),
             half_width_mw=(hi-lo)/2, detectable_fraction=(noise-gain < lo).mean())
        for gain in (0., .5, 1., 2.)
    ])
