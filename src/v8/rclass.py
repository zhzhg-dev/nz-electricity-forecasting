"""H4: monthly load classification, forward-only calibration and weather correction."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.models.demand_v2 import SLOT, ZONE, boundary
from src.v5.profile import PEAK
from src.v6 import long_gap, long_gap_train
from src.v7 import years
from src.v8 import experiment

PARAMS = dict(loss_function="Logloss", depth=5, iterations=200, learning_rate=.05,
              random_seed=8103, thread_count=2, allow_writing_files=False, verbose=False)


def _design(demand, panel, direct):
    """Prepend qualified 2023 issues. Only historical training rows need a label."""
    # The sampler truncates by target, so request an extra day to retain all
    # Dec 31 issues. Its January rows are discarded before joining the panel.
    past, _, _, actual = long_gap_train.samples(
        demand, "2023-01-01", "2024-01-02", experiment.GAP)
    keep = past < boundary("2024-01-01")
    issues = past[keep].append(panel.index[direct])
    y = np.r_[actual[keep], panel.loc[direct, "actual_mw"].to_numpy(float)]
    i = demand.index.get_indexer(issues)
    if (i < 0).any() or not issues.is_unique or not issues.is_monotonic_increasing:
        raise ValueError("Misaligned classifier origins")
    base, _ = long_gap.design(demand, i, experiment.GAP)
    parts, _, _ = experiment.blocks(demand, issues, base)
    x = experiment.matrix(parts, "D10")
    if x.shape != (len(issues), 57) or not np.isfinite(x).all():
        raise ValueError("Invalid D10 classifier features")
    return issues, x, y


def _pool(row, name, targets, event, mask):
    positive = event & mask
    n, pos = int(mask.sum()), int(positive.sum())
    days = targets[positive].tz_convert(ZONE).normalize().nunique()
    ready = pos >= 100 and n - pos >= 100 and days >= 20
    row.update({name + "_n": n, name + "_positive": pos, name + "_negative": n-pos,
                name + "_positive_days": days, name + "_ready": ready,
                name + "_last_target_end_utc": targets[mask].max() + SLOT})
    return ready


def _classify(train, y, test):
    model = CatBoostClassifier(**PARAMS).fit(train, y.astype(int))
    return model.predict_proba(test, thread_count=PARAMS["thread_count"])[:, 1]


def _logit(prob):
    p = np.clip(prob, .0001, .9999)
    return np.log(p / (1.-p))[:, None]


def _logistic(train, y, test, *, platt=False):
    model = LogisticRegression(penalty=None if platt else "l2", C=1., max_iter=1000,
                               solver="lbfgs", tol=1e-8)
    return model.fit(train, y.astype(int)).predict_proba(test)[:, 1]


def _correct(r1, wx, event, train, test):
    """Only W is standardised. The two second-stage fits share rows and logit scale."""
    u, v = _logit(r1[train]), _logit(r1[test])
    scaler = StandardScaler().fit(wx[train])
    dry = _logistic(u, event[train], v)
    wet = _logistic(np.column_stack((u, scaler.transform(wx[train]))), event[train],
                    np.column_stack((v, scaler.transform(wx[test]))))
    return dry, wet


def predict(demand, panel, wx, dry_prob, *, progress=False):
    """Issue R1/R2 for every panel row, including missing targets and cold starts.

    Calibration uses past raw predictions; R2 uses the corresponding R1 values
    exactly as issued at the time, never refitted probabilities or fallbacks.
    """
    issues = panel.index
    targets = pd.DatetimeIndex(panel["target_utc"])
    if (not isinstance(issues, pd.DatetimeIndex) or str(issues.tz) != "UTC" or issues.empty
            or not issues.is_unique or not issues.is_monotonic_increasing or issues.hasnans
            or not issues.equals(issues.floor(SLOT)) or not wx.index.equals(issues)
            or not dry_prob.index.equals(issues) or not wx.columns.is_unique or wx.empty
            or not targets.equals(issues + experiment.LEAD*SLOT)):
        raise ValueError("Misaligned H4 inputs")
    periods = issues.tz_convert(ZONE).tz_localize(None).to_period("M")
    if periods.min() < pd.Period("2024-01") or periods.max() > pd.Period("2026-11"):
        raise ValueError("Unexpected H4 issue month")
    w = wx.to_numpy(dtype=float, na_value=np.nan)
    ok = np.isfinite(w).all(axis=1)
    y = panel["actual_mw"].to_numpy(dtype=float, na_value=np.nan)
    event = y >= PEAK
    direct = panel["route"].eq("direct").to_numpy(dtype=bool)
    history, x, labels = _design(demand, panel, direct)
    htargets = history + experiment.LEAD*SLOT
    hevent = labels >= PEAK
    raw = np.full(len(panel), np.nan)
    r1 = dry_prob.to_numpy(dtype=float, copy=True)
    if not np.isfinite(r1).all() or ((r1 < 0) | (r1 > 1)).any():
        raise ValueError("Invalid empirical fallback probabilities")
    dry, wet = r1.copy(), r1.copy()
    route1 = np.full(len(panel), "empirical", dtype=object)
    route2 = np.full(len(panel), "r1_no_classifier", dtype=object)
    folds = []
    for month in periods.unique():
        cutoff = month.start_time.tz_localize(ZONE).tz_convert("UTC") - years.MARGIN
        scheduled = periods == month
        test = scheduled & direct
        train = np.isfinite(labels) & (htargets + SLOT + years.BUFFER <= cutoff)
        cal = (np.isfinite(raw) & np.isfinite(y)
               & (targets + SLOT + years.BUFFER <= cutoff))
        paired = cal & ok
        row = dict(year=month.year, month=month.month, cutoff_utc=cutoff,
                   scheduled=int(scheduled.sum()), direct_n=int(test.sum()))
        ready = _pool(row, "train", htargets, hevent, train)
        platt = _pool(row, "cal", targets, event, cal)
        correction = _pool(row, "weather", targets, event, paired)
        if ready and test.any():
            current = history.get_indexer(issues[test])
            if (current < 0).any():
                raise ValueError("Missing direct classifier features")
            raw[test] = _classify(x[train], hevent[train], x[current])
            if platt:
                r1[test] = _logistic(_logit(raw[cal]), event[cal], _logit(raw[test]), platt=True)
                route1[test] = "platt"
            else:
                r1[test] = raw[test]
                route1[test] = "raw"
            dry[test] = wet[test] = r1[test]
            use = test & ok
            route2[test & ~ok] = "r1_no_weather"
            route2[use] = "r1_cold"
            if correction and use.any():
                dry[use], wet[use] = _correct(r1, w, event, paired, use)
                route2[use] = "logistic"
        row.update(raw_n=int(np.isfinite(raw[scheduled]).sum()),
                   platt_n=int((route1[scheduled] == "platt").sum()),
                   r2_n=int((route2[scheduled] == "logistic").sum()))
        folds.append(row)
        if progress:
            print(f"H4 {month}: train={row['train_n']} calibration={row['cal_n']} "
                  f"paired={row['weather_n']} R2={row['r2_n']}", flush=True)
    result = pd.DataFrame(dict(R1_raw=raw, R1=r1, R2dry=dry, R2=wet,
                               r1_route=route1, r2_route=route2), index=issues)
    return result, pd.DataFrame(folds)
