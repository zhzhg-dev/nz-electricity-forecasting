"""H3 historical interval experiment: same issued Q101 path, four feedback policies."""
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, ZONE
from src.v8 import paired, qmetrics

SPLIT = 1652.4
MIN_N = 96
MIN_MONTH = 500
MODELS = ("I0", "I1", "I2", "I3")


def _radius(errors, pct):
    # Exact integer rank ceil(p*(n+1)); no interpolation or negative expansion.
    k = (pct*(len(errors)+1)+99)//100 - 1
    return max(0., float(np.partition(errors, k)[k]))


def _calibrate(frame):
    """One complete year, in issue order. Feedback uses only original endpoints."""
    y = frame.actual_mw.to_numpy(float)
    q = frame[["Q101_p05", "Q101_p50", "Q101_p95"]].to_numpy(float)
    issued = frame.fitted.to_numpy(bool)
    high = q[:, 1] >= SPLIT
    ends = pd.DatetimeIndex(frame.target_utc)+SLOT
    available = np.flatnonzero(issued & np.isfinite(y))
    feedback = ends[available]
    lower = q[:, 0]-y
    upper = y-q[:, 2]
    symmetric = np.maximum(lower, upper)
    output = {model: q.copy() for model in MODELS}
    status = {model: np.full(len(q), "raw", dtype=object) for model in MODELS}
    for model in MODELS:
        output[model][~issued] = np.nan
        status[model][~issued] = "missing"

    # Set local midnight *before* subtracting elapsed time, including on DST days.
    days = frame.index.tz_convert(ZONE).normalize()
    for day in days.unique():
        if day.month < 4:
            continue
        a, b = days.searchsorted(day, "left"), days.searchsorted(day, "right")
        active = np.flatnonzero(issued[a:b])+a
        if not active.size:
            continue
        cutoff = day.tz_convert("UTC")-pd.Timedelta(minutes=5, hours=168)
        stop = feedback.searchsorted(cutoff, "right")
        for span in (28, 90):
            start = feedback.searchsorted(cutoff-pd.Timedelta(days=span), "right")
            pool = available[start:stop]
            if len(pool) < MIN_N:
                for model in (("I1", "I2") if span == 28 else ("I3",)):
                    status[model][active] = "cold"
                continue
            if span == 90:
                radius = _radius(symmetric[pool], 90)
                output["I3"][active, 0] -= radius
                output["I3"][active, 2] += radius
                status["I3"][active] = "pool"
                continue
            for level in (False, True):
                rows = active[high[active] == level]
                if not rows.size:
                    continue
                sample = pool[high[pool] == level]
                use_pool = len(sample) < MIN_N
                if use_pool:
                    sample = pool
                radius = _radius(symmetric[sample], 90)
                output["I1"][rows, 0] -= radius
                output["I1"][rows, 2] += radius
                output["I2"][rows, 0] -= _radius(lower[sample], 95)
                output["I2"][rows, 2] += _radius(upper[sample], 95)
                for model in ("I1", "I2"):
                    status[model][rows] = "fallback" if use_pool else "group"
    for values in output.values():
        values[:, 0] = np.maximum(0., values[:, 0])
    return output, status


def _slices(target, high):
    nz = target.tz_convert(ZONE)
    both = np.ones(len(target), dtype=bool)
    for period, mask in (("all", both), ("2025", nz.year == 2025), ("2026", nz.year == 2026)):
        yield period, "all", mask
        yield period, "winter", mask & nz.month.isin([6, 7, 8])
        yield period, "hour_06_12", mask & (nz.hour >= 6) & (nz.hour < 12)
        yield period, "hour_18_24", mask & (nz.hour >= 18)
        yield period, "p50_low", mask & ~high
        yield period, "p50_high", mask & high
        if period != "all":
            for month in range(4, 12):
                yield f"{period}-{month:02d}", "all", mask & (nz.month == month)


def _decision(contrasts):
    main = contrasts.loc[contrasts.stratum.eq("all")].set_index("period")
    rows = []
    for period in ("all", "2025", "2026"):
        row = main.loc[period]
        months = main.loc[main.index.str.len() == 7]
        if period != "all":
            months = months.loc[months.index.str.startswith(period)]
        months = months.loc[months.n >= MIN_MONTH]
        worst = months.coverage.min()
        reference = months.reference_coverage.min()
        tests = [
            ("score_gain_fraction", row.gain_fraction, ">=", .02, row.gain_fraction >= .02),
            ("coverage_min", row.coverage, ">=", .88, row.coverage >= .88),
            ("coverage_max", row.coverage, "<=", .92, row.coverage <= .92),
            ("width_ratio", row.width_ratio, "<=", 1.03, row.width_ratio <= 1.03),
            ("worst_month_coverage", worst, ">=", reference, worst >= reference)]
        for rule, value, op, threshold, passed in tests:
            rows.append(dict(period=period, first_target_nz=row.first_target_nz,
                             last_target_nz=row.last_target_nz, n=row.n, rule=rule,
                             value=value, operator=op, threshold=threshold, passed=passed,
                             eligible_months=len(months),
                             worst_month=months.coverage.idxmin() if len(months) else None,
                             reference_worst_month=months.reference_coverage.idxmin()
                             if len(months) else None))
    return pd.DataFrame(rows)


def evaluate(frame):
    """Evaluate both years independently; use the NZ issue date for April entry only."""
    if (not frame.index.equals(qmetrics._schedule())
            or not pd.DatetimeIndex(frame.target_utc).equals(frame.index+12*SLOT)):
        raise ValueError("incomplete or misaligned Q101 schedule")
    if not pd.api.types.is_bool_dtype(frame.fitted) or frame.fitted.isna().any():
        raise ValueError("invalid fitted flag")
    raw = frame[["Q101_p05", "Q101_p50", "Q101_p95"]].to_numpy(float)
    fitted = frame.fitted.to_numpy(bool)
    if (not np.isfinite(raw[fitted]).all() or (raw[fitted] < 0).any()
            or (np.diff(raw[fitted], axis=1) < 0).any()
            or not np.isnan(raw[~fitted][:, [0, 2]]).all()):
        raise ValueError("invalid Q101 intervals")

    years = frame.index.tz_convert(ZONE).year
    parts = [_calibrate(frame.loc[years == year]) for year in qmetrics.YEARS]
    window = frame.index.tz_convert(ZONE).month >= 4
    output, status = [{m: np.concatenate([p[k][m] for p in parts])[window] for m in MODELS}
                      for k in (0, 1)]
    target = pd.DatetimeIndex(frame.target_utc)[window]
    local = target.tz_convert(ZONE)
    issued = fitted[window]
    y = frame.actual_mw.to_numpy(float)[window]
    n_valid = issued & np.isfinite(y)
    scores, contrasts = [], []
    for period, group, mask in _slices(target, output["I0"][:, 1] >= SPLIT):
        if group.startswith("p50_"):
            # A point fallback has no raw Q101 median; never assign it a level.
            mask &= issued
        used = mask & n_valid
        dates = local[used]
        key = dict(period=period, stratum=group, first_target_nz=dates.min(),
                   last_target_nz=dates.max(), scheduled=mask.sum(), issued=issued[mask].sum())
        losses, metrics = {}, {}
        obs = y[used]
        for model, intervals in output.items():
            values = intervals[used]
            metrics[model] = result = qmetrics._scores(obs, values)
            low, _, upper = values.T
            losses[model] = upper-low + 20*(np.maximum(low-obs, 0.)+np.maximum(obs-upper, 0.))
            scores.append(dict(**key, model=model, **result,
                               upper_miss_rate=qmetrics._mean(obs > upper),
                               lower_miss_rate=qmetrics._mean(obs < low),
                               cold_start=(status[model][mask] == "cold").sum(),
                               pooled_fallback=(status[model][mask] == "fallback").sum()))
        delta = losses["I2"]-losses["I1"]
        candidate, base = metrics["I2"], metrics["I1"]
        ref = base["interval_score"]
        width = base["width_mw"]
        diff = qmetrics._mean(delta)
        bounds = paired.bounds(target[used], delta) if len(delta) else qmetrics.EMPTY_BOUNDS
        contrasts.append(dict(**key, n=len(obs), contrast="I2-I1", delta_mw=diff,
                              interval_score=candidate["interval_score"], reference_score=ref,
                              gain_fraction=-diff/ref if ref > 0 else np.nan,
                              coverage=candidate["coverage"], reference_coverage=base["coverage"],
                              width_ratio=candidate["width_mw"]/width if width > 0 else np.nan,
                              **bounds))
    table = pd.DataFrame(contrasts)
    return dict(interval_scores=pd.DataFrame(scores), interval_contrasts=table,
                interval_decision=_decision(table))
