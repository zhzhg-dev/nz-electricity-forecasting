"""Offline UNI +6 h points at a five-slot load gap; no fitted serving weights."""
import json

import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, ZONE
from src.models.registry import digest
from src.v5 import benchmark, weather
from src.v6 import exposure

LEAD = 12*SLOT
PRIOR = 14*48  # informative half-hours, not independent observations


def _weight(nhits, thermal, actual):
    """Shrink a bounded absolute-loss fit towards the fixed 50/50 reference."""
    spread = thermal-nhits
    useful = spread != 0
    n = int(useful.sum())
    if n < PRIOR:
        return .5
    # |y - n - w*(t - n)| = |t - n| * |(y - n)/(t - n) - w|.
    # The lower weighted median minimizes absolute loss before shrinkage.
    ratio = (actual[useful]-nhits[useful])/spread[useful]
    order = ratio.argsort(kind="stable")
    mass = np.abs(spread[useful][order]).cumsum()
    raw = ratio[order[mass.searchsorted(mass[-1]/2)]]
    return .5 + n/(n+PRIOR)*(np.clip(raw, 0., 1.)-.5)


def _adaptive(frame):
    """Fit once per NZ issue month, even if its first archived boundary is missing."""
    issues = frame.index
    months = issues.tz_convert(ZONE).tz_localize(None).to_period("M")
    available = issues+LEAD+SLOT+weather.BUFFER
    weights = np.empty(len(frame))
    for month in months.unique():
        cutoff = month.start_time.tz_localize(ZONE).tz_convert("UTC")-weather.MARGIN
        past = frame.loc[available <= cutoff]
        weights[months == month] = _weight(past.nhits.to_numpy(), past.weather.to_numpy(),
                                          past.actual_mw.to_numpy())
    return weights


def _combine(frame, slow):
    """Match the slow-weather sensitivity without an inner join dropping any cases."""
    dates = [exposure.ISSUE, exposure.TARGET]
    for source in (frame, slow):
        for field in dates:
            exposure._grid(source[field])
        if not (source[dates[0]]+LEAD == source[dates[1]]).all():
            raise ValueError("Expected six-hour lead")
    primary, late = [s.set_index(dates[0], verify_integrity=True).sort_index()
                     for s in (frame, slow)]
    keys = [dates[1], "actual_mw"]
    if primary.empty or not primary[keys].equals(late[keys]):
        raise ValueError("Unmatched slow weather targets or labels")
    values = primary[["actual_mw", "nhits_mw", "weather_mw", "dry_mw"]].assign(slow=late.p50)
    if not np.isfinite(values.to_numpy()).all() or (values.to_numpy() < 0).any():
        raise ValueError("Expected finite nonnegative MW")
    out = values[["actual_mw", "nhits_mw", "weather_mw"]].rename(
        columns={"nhits_mw": "nhits", "weather_mw": "weather"})
    out["dry_mix"] = .5*(out.nhits+values.dry_mw)
    out["equal"] = .5*(out.nhits+out.weather)
    out["slow_mix"] = .5*(out.nhits+values.slow)
    weights = _adaptive(out)
    out["adaptive"] = (1-weights)*out.nhits+weights*out.weather
    out["weight"] = weights  # share on the +8 h weather specialist
    return out


def panel():
    """Align the archived 16,008 point predictions; never read settlement prices."""
    expected = json.loads(exposure.META.read_bytes())["sha256"]
    for path in (benchmark.PRIMARY, weather.CASES):
        if digest(path.read_bytes()) != expected[path.name]:
            raise ValueError("Unexpected short-gap prediction archive")
    meta = json.loads(weather.RECORD.read_bytes())
    if (meta["delay_slots"] != 5 or meta["horizon_hours"] != 6
            or meta["assumed_lag_hours"] != {"no_weather": None, "weather": 8, "weather_slow": 12}
            or meta["label_buffer_days"] != 7 or meta["issue_margin_minutes"] != 5):
        raise ValueError("Incompatible weather study")
    # forecasts() validates the full weather panel and the original two-window
    # grid, but only returns the no-weather and +8 h variants for comparison.
    base = exposure.forecasts()
    dates = [exposure.ISSUE, exposure.TARGET]
    cases = pd.read_csv(weather.CASES, usecols=dates+["model", "actual_mw", "p50"],
                        parse_dates=dates)
    return _combine(base, cases.loc[cases.model == "weather_slow"])
