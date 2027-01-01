"""Forward-only onset scores from adjacent, already-issued V8 forecasts."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.demand_v2 import SLOT, ZONE
from src.v7 import years
from src.v8.experiment import LEAD

PARAMS = dict(loss_function="Logloss", depth=4, iterations=160, learning_rate=.05,
              random_seed=9107, thread_count=2, task_type="CPU",
              allow_writing_files=False, verbose=False)
LINEAR_C = .1
MIN_POSITIVE, MIN_DAYS, MIN_NEGATIVE = 30, 15, 100
# Do not let an additional truth, previous-target or audit column become a feature.
CONTEXT = {
    "base", "weekly", "ramp", "holiday", "weekend", "sin", "cos", "volatility",
    "local_median", "local_ramp", "median_delta", "ramp_delta",
    *(f"{key}_{field}" for key in ("k1", "k2", "k3", "k4", "j1", "j2", "j3")
      for field in ("shift_slots", "available")),
}
WEATHER = {"auckland_c", "whangarei_c", "site_spread", "heating_degree_hours",
           "cold_tail", "cooling", "heat_diff_1d", "heat_diff_7d"}


def _design(panel, context, wx, points):
    issues = panel.index
    direct = panel.route.eq("direct").to_numpy(bool)
    if (not context.index.equals(issues[direct]) or not wx.index.equals(issues)
            or not points.index.equals(issues)
            or not all(df.columns.is_unique for df in (points, context, wx))
            or "base" not in context or not set(context).issubset(CONTEXT)
            or wx.empty or not set(wx).issubset(WEATHER)):
        raise ValueError("misaligned or unexpected V8 inputs")
    ctx = context.astype(float).reindex(issues)
    base = ctx.base.to_numpy(float)
    if not np.array_equal(base[np.isfinite(base)], panel.D10.to_numpy(float)[np.isfinite(base)]):
        raise ValueError("D10 context mismatch")

    p = points.R0.to_numpy(float, na_value=np.nan)
    mw = points.ridge_mw.to_numpy(float, na_value=np.nan)
    if ((p < 0) | (p > 1)).any() or (mw < 0).any():
        raise ValueError("invalid R0 or Ridge forecast")
    ridge = (direct & points.point_fitted.eq(True).to_numpy(bool, na_value=False)
             & points.r0_route.eq("ridge").to_numpy(bool, na_value=False))
    # Never shift on the filtered sample: retain December and reject schedule gaps.
    adjacent = np.r_[False, issues[1:]-issues[:-1] == SLOT]
    pair = adjacent & ridge & np.r_[False, ridge[:-1]]

    def triple(v):
        previous = np.r_[np.nan, v[:-1]]
        return v, previous, v-previous

    clipped = np.clip(p, .0001, .9999)
    logits = np.log(clipped/(1.-clipped))
    current, prior, delta = triple(p)
    x = np.column_stack((current, prior, delta, *triple(logits), *triple(mw),
                         ctx.to_numpy(float), wx.to_numpy(float, na_value=np.nan)))
    return x, current*(1.-prior), pair & np.isfinite(x).all(axis=1)


def _predict(x_train, y_train, x_test):
    linear = make_pipeline(StandardScaler(), LogisticRegression(
        C=LINEAR_C, solver="lbfgs", max_iter=1000, tol=1e-8))
    tree = CatBoostClassifier(**PARAMS)
    linear.fit(x_train, y_train)
    tree.fit(x_train, y_train)
    return (linear.predict_proba(x_test)[:, 1],
            tree.predict_proba(x_test, thread_count=PARAMS["thread_count"])[:, 1])


def fit(panel, context, wx, points, label, *, progress=False):
    """Fit on mature onset labels, not on the scoring calendar or test outcomes.

    Edge is a ranking proxy, not a joint probability. On an unusable pair or a
    cold month, use the same unconditional mature-label rate for all scores.
    """
    issues = panel.index
    targets = pd.DatetimeIndex(panel.target_utc)
    ends = targets+SLOT
    if (not isinstance(issues, pd.DatetimeIndex) or str(issues.tz) != "UTC" or issues.empty
            or issues.hasnans or not issues.is_unique or not issues.is_monotonic_increasing
            or not issues.equals(issues.floor(SLOT)) or not targets.equals(issues+LEAD*SLOT)
            or ("target_end_utc" in panel and not pd.DatetimeIndex(panel.target_end_utc).equals(ends))
            or not isinstance(label, pd.Series) or not label.index.equals(issues)
            or not pd.api.types.is_bool_dtype(panel.scored) or panel.scored.isna().any()):
        raise ValueError("misaligned onset schedule or labels")
    y = label.to_numpy(float, na_value=np.nan)
    if not (np.isnan(y) | (y == 0) | (y == 1)).all():
        raise ValueError("expected binary onset labels or NaN")
    scored = panel.scored.to_numpy(bool)
    periods = issues.tz_convert(ZONE).tz_localize(None).to_period("M")
    months = periods[scored].unique()
    if months.empty or not (months.year.isin([2025, 2026]) & (months.month <= 11)).all():
        raise ValueError("unexpected onset scoring month")
    x, edge, available = _design(panel, context, wx, points)
    values = np.full((len(panel), 3), np.nan)
    fitted = np.zeros(len(panel), bool)
    rows = []
    for month in months:
        cutoff = month.start_time.tz_localize(ZONE).tz_convert("UTC")-years.MARGIN
        mature = (ends + years.BUFFER <= cutoff) & np.isfinite(y)
        train = mature & available
        positive = train & (y == 1)
        days = targets[positive].tz_convert(ZONE).normalize().nunique()
        n, pos = int(train.sum()), int(positive.sum())
        cold = pos < MIN_POSITIVE or n-pos < MIN_NEGATIVE or days < MIN_DAYS
        scheduled = scored & (periods == month)
        test = scheduled & available
        rate = (y[mature].sum()+.5)/(mature.sum()+1)
        values[scheduled] = rate
        if not cold and test.any():
            linear, tree = _predict(x[train], y[train].astype(int), x[test])
            values[test] = np.column_stack((edge[test], linear, tree))
            fitted[test] = True
        count = int(fitted[scheduled].sum())
        rows.append(dict(
            year=month.year, month=month.month, cutoff_utc=cutoff,
            last_target_end_utc=ends[train].max(), last_history_end_utc=ends[mature].max(),
            train_n=n, positive_n=pos, negative_n=n-pos, positive_days=days,
            features=x.shape[1], history_n=mature.sum(), history_rate=rate,
            scheduled=scheduled.sum(), available_n=test.sum(), fitted_n=count,
            fallback_n=scheduled.sum()-count, cold_start=bool(cold),
        ))
        if progress:
            print(f"Onset {month}: train={n}, positive={pos} on {days} dates, "
                  f"fitted={count}/{scheduled.sum()}", flush=True)

    scores = pd.DataFrame(values[scored], columns=["edge", "linear", "tree"], index=issues[scored])
    if not ((values[scored] >= 0.) & (values[scored] <= 1.)).all():
        raise ValueError("invalid onset scores")
    scores["fitted"] = fitted[scored]
    return scores, pd.DataFrame(rows)
