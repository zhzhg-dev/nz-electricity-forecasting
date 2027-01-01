"""Monthly point controls and empirical high-load probabilities for UNI V8."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from src.models.demand_v2 import SLOT, ZONE
from src.v5 import weather
from src.v5.profile import PEAK
from src.v7 import years
from src.v8.experiment import GAP, LEAD
from src.v8.qfit import MIN_DAYS, MIN_TRAIN


def _design(panel, context, wx, demand, direct, targets):
    issues = panel.index
    if (str(issues.tz) != "UTC" or issues.empty or not issues.is_unique
            or not issues.is_monotonic_increasing or not issues.equals(issues.floor(SLOT))
            or not targets.equals(issues+LEAD*SLOT) or not wx.index.equals(issues)
            or not context.index.equals(issues[direct]) or not context.columns.is_unique
            or not wx.columns.is_unique or not context.columns.intersection(wx.columns).empty
            or not np.isfinite(context.to_numpy(float)).all()
            or not np.array_equal(context.base, panel.loc[direct, "D10"])):
        raise ValueError("misaligned D10, weather or target keys")
    # j is the start of the last visible half hour, not the first hidden slot.
    last = demand.reindex(issues-(GAP+1)*SLOT).to_numpy(float)
    ctx = context.astype(float).reindex(issues)
    nz = targets.tz_convert(ZONE)
    clock = (nz.hour*60+nz.minute)/1440.
    season = (nz.dayofyear-1)/np.where(nz.is_leap_year, 366., 365.)
    weekdays = np.eye(7)[nz.weekday]
    linear = np.column_stack((weekdays, ctx.holiday, last, panel.weekly))
    if not np.isfinite(linear[direct]).all():
        raise ValueError("missing last visible load or weekly anchor")
    temps = wx[["auckland_c", "whangarei_c"]].to_numpy(float)
    gam = np.column_stack((clock, season, temps, linear))
    ridge = np.column_stack((ctx.to_numpy(float), wx.to_numpy(float)))
    return ridge, gam


def _gam(x, y, train, test):
    """Periodic calendar splines, smooth temperatures and additive linear controls."""
    def basis(col, knots, periodic):
        a, b = x[train, col:col+1], x[test, col:col+1]
        if not periodic and np.ptp(a) == 0:
            return np.zeros((len(a), 1)), np.zeros((len(b), 1))
        # The calendar spans a known full cycle, even in a partial training year.
        spline = SplineTransformer(
            n_knots=knots, include_bias=False,
            knots=np.linspace(0., 1., knots)[:, None] if periodic else "uniform",
            extrapolation="periodic" if periodic else "constant",
        )
        return spline.fit_transform(a), spline.transform(b)

    blocks = [basis(0, 12, True), basis(1, 8, True), basis(2, 6, False),
              basis(3, 6, False), (x[train, 4:], x[test, 4:])]
    fit_x, pred_x = (np.column_stack(cols) for cols in zip(*blocks, strict=True))
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.))
    return np.maximum(0., model.fit(fit_x, y[train]).predict(pred_x))


def _points(x, z, y, base, train, test):
    model = make_pipeline(StandardScaler(), Ridge(alpha=1200.))
    model.fit(x[train], y[train]-base[train])
    update = model.predict(x[test]).clip(-150., 150.)
    return np.maximum(0., base[test]+update), _gam(z, y, train, test)


def predict(panel, context, wx, demand, *, progress=False):
    """Replay all issue months, including unscored warm-up and year-end rows.

    History is an unconditional smoothed frequency over all mature panel labels.
    Ridge neighbors must have actual earlier monthly Ridge forecasts, never
    fitted values or substituted D10 forecasts. Dry neighbors use direct D10.
    """
    issues = panel.index
    targets = pd.DatetimeIndex(panel.target_utc)
    ends = targets+SLOT
    periods = issues.tz_convert(ZONE).tz_localize(None).to_period("M")
    direct = panel.route.eq("direct").to_numpy(bool)
    base = panel.D10.to_numpy(float)
    y = panel.actual_mw.to_numpy(float)
    if np.isinf(y).any() or (y < 0).any() or weather.THRESHOLD != PEAK:
        raise ValueError("invalid demand or inconsistent peak threshold")
    x, z = _design(panel, context, wx, demand, direct, targets)
    ready = direct & np.isfinite(x).all(axis=1)
    ridge, gam = base.copy(), base.copy()
    fitted = np.zeros(len(y), bool)
    r0, dry = np.full((2, len(y)), np.nan)
    route = np.full(len(y), "history", dtype=object)
    rows = []
    for month in periods.unique():
        cutoff = month.start_time.tz_localize(ZONE).tz_convert("UTC")-years.MARGIN
        limit = cutoff-years.BUFFER
        mature = (ends <= limit) & np.isfinite(y)
        recent = mature & (ends > limit-weather.WINDOW)
        train = mature & ready
        days = targets[train].tz_convert(ZONE).normalize().nunique()
        cold = train.sum() < MIN_TRAIN or days < MIN_DAYS
        scheduled = periods == month
        test = scheduled & ready
        if not cold and test.any():
            ridge[test], gam[test] = _points(x, z, y, base, train, test)
            fitted[test] = True

        frequency = ((y[recent] >= PEAK).sum()+.5)/(recent.sum()+1)
        dry[scheduled] = r0[scheduled] = frequency
        dry_pool, ridge_pool = recent & direct, recent & fitted
        dry_test = scheduled & direct
        if dry_pool.sum() >= weather.NEIGHBORS and dry_test.any():
            _, dry[dry_test] = weather.conditional(base[dry_pool], y[dry_pool], base[dry_test])
            missing = dry_test & ~ready
            r0[missing], route[missing] = dry[missing], "dry"
        wet = scheduled & fitted
        if ridge_pool.sum() >= weather.NEIGHBORS and wet.any():
            _, r0[wet] = weather.conditional(ridge[ridge_pool], y[ridge_pool], ridge[wet])
            route[wet] = "ridge"

        rows.append(dict(
            year=month.year, month=month.month, cutoff_utc=cutoff,
            last_target_end_utc=ends[train].max(), last_history_end_utc=ends[recent].max(),
            train_n=train.sum(), train_days=days, cold_start=bool(cold),
            scheduled=scheduled.sum(), weather_n=test.sum(), fitted_n=wet.sum(),
            history_n=recent.sum(), dry_pool_n=dry_pool.sum(), ridge_pool_n=ridge_pool.sum(),
            history_rate=frequency, r0_history_n=(route[scheduled] == "history").sum(),
            r0_dry_n=(route[scheduled] == "dry").sum(), r0_ridge_n=(route[scheduled] == "ridge").sum(),
        ))
        if progress:
            print(f"R0 {month}: train={train.sum()} fitted={wet.sum()}/{scheduled.sum()} "
                  f"ridge_pool={ridge_pool.sum()}", flush=True)

    if (not np.isfinite([r0, dry]).all() or not np.isfinite(ridge[direct]).all()
            or not np.isfinite(gam[direct]).all()):
        raise ValueError("missing probabilities or point forecasts")
    result = pd.DataFrame(dict(R0=r0, dry_prob=dry, ridge_mw=ridge, gam_mw=gam,
                               point_fitted=fitted, r0_route=route), index=issues)
    return result, pd.DataFrame(rows)
