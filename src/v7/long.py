"""Residual weather ablation for prescribed artificial load masks, never live issuance."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.demand_v2 import SLOT, ZONE, boundary
from src.v5 import profile, weather
from src.v6 import long_gap, long_gap_train

FIRST, STOP = boundary("2026-01-01"), boundary("2026-12-01")
CALENDAR = pd.date_range(FIRST.tz_convert(ZONE), STOP.tz_convert(ZONE), freq="MS").tz_convert("UTC")
DELAYS = (8, 18, 24, 36)
LEAD = long_gap.LEAD * SLOT


def inputs(demand, delay):
    """Frozen raw estimate; its calibrated median uses a later offset only for evaluation."""
    if delay not in DELAYS:
        raise ValueError("unplanned delay")
    issues, x, anchor, y = long_gap_train.samples(demand, "2025-10-10", "2026-12-01", delay)
    _, tree = long_gap.load()
    raw = anchor + profile.residual(tree, x)
    frozen = np.maximum(0., raw + tree["offset"][np.searchsorted(long_gap.EDGES, delay), 1])
    context = pd.DataFrame(dict(base=raw, weekly=raw-x[:, 4], ramp=raw-x[:, 5],
                                holiday=x[:, 14], weekend=x[:, 12] >= 5,
                                sin=x[:, 15], cos=x[:, 16], volatility=x[:, 10]))
    return issues, context, y, frozen, x[:, 4]


def features(archive, issues, context, lag):
    if lag is None:
        return context
    init, thermal = weather.weather_inputs(archive, issues, lag)
    if (init + pd.Timedelta(hours=lag) > issues-weather.MARGIN).any():
        raise ValueError("future weather vintage")
    # Those three V5 features tie temperature to the last visible load at d=5.
    thermal = thermal.drop(columns=["heating_change", "ramp_diff_1d", "ramp_diff_7d"])
    return context.join(thermal)


def monthly(issues, x, truth):
    """Train expanding point corrections; calibrate with the actual prior predictions."""
    if (not issues.is_monotonic_increasing or not issues.is_unique or issues.tz is None
            or not issues.equals(issues.floor(SLOT)) or len(x) != len(issues)
            or not x.index.equals(pd.RangeIndex(len(issues))) or truth.shape != (len(issues),)
            or not np.isfinite(x.to_numpy(dtype=float)).all() or not np.isfinite(truth).all()):
        raise ValueError("invalid long-gap training panel")
    base = x.base.to_numpy()
    point = base.copy()
    bounds = np.full((len(issues), 3), np.nan)
    risk = np.full(len(issues), np.nan)
    ends = issues + LEAD + SLOT
    fits = []
    for first, stop in zip(CALENDAR[:-1], CALENDAR[1:], strict=True):
        cutoff = first - weather.MARGIN
        train = ends + weather.BUFFER <= cutoff
        pool = train & (ends > cutoff-weather.BUFFER-weather.WINDOW)
        test = (issues >= first) & (issues < stop)
        if pool.sum() < weather.NEIGHBORS or not test.any() or (test & train).any():
            raise ValueError("insufficient mature history or empty fold")
        model = make_pipeline(StandardScaler(), Ridge(alpha=1200.))
        model.fit(x[train], (truth-base)[train])
        update = model.predict(x[test]).clip(-150., 150.)
        point[test] += update
        q, risk[test] = weather.conditional(point[pool], truth[pool], point[test])
        bounds[test] = q[:, [0, 3, -1]]
        fits.append(dict(fit_utc=cutoff, n_fit=train.sum(), last_target_end_utc=ends[train].max(),
                         n_cal=pool.sum(), evaluated=test.sum(), clipped=(abs(update) >= 150.).sum()))
    keep = (issues >= FIRST) & (issues < STOP)
    arm = pd.DataFrame(bounds[keep], index=issues[keep], columns=["p05", "p50", "p95"])
    arm["risk"], arm["point"] = risk[keep], point[keep]
    if not np.isfinite(arm.to_numpy()).all():
        raise ValueError("missing prediction")
    return arm, pd.DataFrame(fits)

def panel(demand, archive, delay):
    issues, context, actual, frozen, weekly = inputs(demand, delay)
    test = (issues >= FIRST) & (issues < STOP)
    data = pd.DataFrame(dict(actual_mw=actual[test], frozen=frozen[test], weekly=weekly[test]),
                        index=issues[test])
    if len(data) != 16020:
        raise ValueError("incomplete long-gap evaluation calendar")
    arms, audits = {}, []
    for name, lag in weather.LAGS.items():
        x = features(archive, issues, context, lag)
        arm, fits = monthly(issues, x, actual)
        if not arm.index.equals(data.index):
            raise ValueError("unmatched weather issue")
        data[name] = arm.point
        arms[name] = arm
        audits.append(fits.assign(model=name, delay_slots=delay))
        if delay == 24:
            from src.v7 import quantiles

            quant = quantiles.predict(issues, x, actual, context.base.to_numpy())
            if not quant.index.equals(data.index):
                raise ValueError("unmatched quantile issue")
            key = {"weather": "quantile", "no_weather": "quantile_dry",
                   "weather_slow": "quantile_slow"}[name]
            data[key] = quant.p50
            arms[key] = quant
    if delay == 24:
        data["empirical_p50"] = arms["weather"].p50
    return data, arms, pd.concat(audits, ignore_index=True)
