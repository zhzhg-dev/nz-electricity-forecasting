"""Score the historical 12-hour observation gap Q experiment on shared NZ target keys."""
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, ZONE, boundary
from src.v8 import paired

YEARS = (2025, 2026)
ARMS = {8: tuple(f"Q{i:03b}" for i in range(8)), 12: ("Q100", "Q101")}
PRIMARY = ("Q101", "Q100")
PAIRS = {8: (PRIMARY, ("Q001", "Q000"), ("Q011", "Q010"), ("Q111", "Q110"),
             ("Q101", "Q001")), 12: (PRIMARY,)}
QUANTILES = ("p05", "p50", "p95")
EMPTY_BOUNDS = dict(dates=0, equal_date_mw=np.nan, lo_7d=np.nan, hi_7d=np.nan,
                    lo_14d=np.nan, hi_14d=np.nan, fixed_share_7d=np.nan, fixed_share_14d=np.nan)


def _schedule():
    def grid(y):
        return pd.date_range(boundary(f"{y}-01-01"), boundary(f"{y}-12-01")-12*SLOT,
                             freq=SLOT, inclusive="left")

    return grid(2025).append(grid(2026))


def _audit(frame, lag):
    if (not frame.columns.is_unique or not frame.index.equals(_schedule())
            or not pd.DatetimeIndex(frame.target_utc).equals(frame.index+12*SLOT)):
        raise ValueError("expected complete ordered UTC issue and target grids")
    for field in ("weather_ok", "fitted"):
        if not pd.api.types.is_bool_dtype(frame[field]) or frame[field].isna().any():
            raise ValueError(f"invalid {field} flag")
    direct = frame.route.eq("direct").to_numpy()
    fit = frame.fitted.to_numpy(bool)
    ready = frame.weather_ok.to_numpy(bool)
    served = direct | frame.weekly.notna().to_numpy()
    if (not frame.route.isin(["direct", "history_gaps", "missing_last", "no_weekly"]).all()
            or (fit & ~(direct & ready)).any()
            or not np.array_equal(frame.route.eq("no_weekly"), frame.weekly.isna())):
        raise ValueError("inconsistent route, weather or fitted flag")
    for key in ("actual_mw", "weekly"):
        v = frame[key].to_numpy(float)
        if np.isinf(v).any() or (v < 0).any():
            raise ValueError("invalid actual or weekly values")
    for arm in ARMS[lag]:
        base = frame["D"+arm[1:3]].where(direct, frame.weekly).to_numpy(float)
        q = frame[[arm+"_"+s for s in QUANTILES]].to_numpy(float)
        if (not np.isfinite(base[served]).all() or (base < 0).any()
                or not np.isfinite(q[fit]).all() or (q[fit] < 0).any()
                or (np.diff(q[fit], axis=1) < 0).any()):
            raise ValueError("invalid base forecast or quantile triplet")
        if (not np.isnan(q[~fit][:, [0, 2]]).all()
                or not np.array_equal(q[~fit, 1], base[~fit], equal_nan=True)):
            raise ValueError("wrong fallback point or invented interval")
    return direct, fit, ready, served


def _periods(targets):
    nz = targets.tz_convert(ZONE)
    winter = nz.month.isin([6, 7, 8])
    yield "all", np.ones(len(nz), dtype=bool)
    yield "winter", winter
    for year in YEARS:
        one_year = nz.year == year
        yield str(year), one_year
        yield f"{year}_winter", one_year & winter
        for month in range(1, 12):
            yield f"{year}-{month:02d}", one_year & (nz.month == month)


def _mean(v):
    return float(v.mean()) if len(v) else np.nan


def _scores(y, triplet):
    low, point, high = triplet.T
    err = point-y
    above, below = y > high, y < low
    width = high-low
    score = width + 20*(np.maximum(0., low-y)+np.maximum(0., y-high))
    diff = y[:, None]-triplet
    level = np.array([.05, .50, .95])
    pinball = np.maximum(level*diff, (level-1.)*diff)
    return dict(n=len(y), mae_mw=_mean(abs(err)), rmse_mw=_mean(err**2)**.5,
                bias_mw=_mean(err), interval_score=_mean(score),
                coverage=_mean(~(above | below)), width_mw=_mean(width),
                upper_misses=int(above.sum()), lower_misses=int(below.sum()),
                pinball_05=_mean(pinball[:, 0]), pinball_50=_mean(pinball[:, 1]),
                pinball_95=_mean(pinball[:, 2]))


def _decision(coverage, contrasts):
    """Only the d=24 H2 diagnostic; the observation-gap interaction needs d=5 too."""
    freq = coverage.set_index(["lag_hours", "period"]).fraction
    h2 = contrasts.loc[contrasts.contrast == "Q101-Q100"].set_index(["lag_hours", "period"])
    rows = []
    for lag in (8, 12):
        for year in YEARS:
            for label, minimum in ((str(year), .90), (f"{year}_winter", .95)):
                fraction = freq.loc[lag, label]
                rows.append((f"ready_{lag}h_{label}", fraction, ">=", minimum, fraction >= minimum))
    for year in YEARS:
        gain = -h2.loc[(8, f"{year}_winter"), "delta_mw"]
        rows.append((f"gain_{year}_winter_mw", gain, ">", 0., gain > 0.))
    gain = h2.loc[(8, "winter"), "gain_fraction"]
    rows.append(("pooled_winter_gain_fraction", gain, ">=", .02, gain >= .02))
    slow_gain = -h2.loc[(12, "winter"), "delta_mw"]
    rows.append(("slow_winter_gain_mw", slow_gain, ">", 0., slow_gain > 0.))
    return pd.DataFrame(rows, columns=["rule", "value", "operator", "threshold", "passed"])


def evaluate(panels):
    """Within each lag, score all arms on identical targets including empty months.

    Intervals are raw, uncalibrated triplets on the fitted sample only. Strategy
    scores include the specified demand-tree and weekly fallbacks. Availability
    uses observed, direct D rows, not the (potentially smaller) fitted sample.
    """
    if set(panels) != set(ARMS):
        raise ValueError("expected both 8 h and 12 h weather panels")
    common = ["target_utc", "actual_mw", "route", "weekly", "D10"]
    if not panels[8][common].equals(panels[12][common]):
        raise ValueError("mismatched weather scenario rows")
    coverage, scores, strategy, contrasts = [], [], [], []
    for lag in (8, 12):
        frame = panels[lag]
        direct, fit, ready, served = _audit(frame, lag)
        target = pd.DatetimeIndex(frame.target_utc)
        y = frame.actual_mw.to_numpy(float)
        observed = np.isfinite(y)
        predictions = {a: frame[[a+"_"+q for q in QUANTILES]].to_numpy(float) for a in ARMS[lag]}
        for period, select in _periods(target):
            key = dict(lag_hours=lag, period=period)
            eligible = select & direct & observed
            used = select & fit & observed
            full = select & served & observed
            coverage.append(dict(
                **key, scheduled=select.sum(), eligible=eligible.sum(), ready=ready[eligible].sum(),
                fraction=_mean(ready[eligible]), fitted=fit[select].sum(), n=used.sum(),
                missing_weather=(select & direct & ~ready).sum(),
                missing_weather_eligible=(eligible & ~ready).sum(),
                unissued_observed=(select & ~served & observed).sum(),
                cold_start=(select & direct & ready & ~fit).sum(),
                weekly_fallback=(select & ~direct & served).sum(),
                unissued=(select & ~served).sum(), missing_actual=(select & ~observed).sum(),
                served_scored=full.sum()))
            losses = {}
            for arm, q in predictions.items():
                losses[arm] = abs(q[used, 1]-y[used])
                scores.append(dict(**key, model=arm, **_scores(y[used], q[used])))
                strategy.append(dict(**key, model=arm, n=full.sum(),
                                     mae_mw=_mean(abs(q[full, 1]-y[full]))))
            for candidate, reference in PAIRS[lag]:
                delta = losses[candidate]-losses[reference]
                ref = _mean(losses[reference])
                diff = _mean(delta)
                uncertainty = paired.bounds(target[used], delta) if len(delta) else EMPTY_BOUNDS
                contrasts.append(dict(
                    **key, contrast=f"{candidate}-{reference}", n=len(delta),
                    mae_mw=_mean(losses[candidate]), reference_mae_mw=ref,
                    delta_mw=diff, gain_fraction=-diff/ref if ref > 0 else np.nan,
                    **uncertainty))
    coverage, contrasts = pd.DataFrame(coverage), pd.DataFrame(contrasts)
    return dict(coverage=coverage, scores=pd.DataFrame(scores), strategy=pd.DataFrame(strategy),
                contrasts=contrasts, decision=_decision(coverage, contrasts))
