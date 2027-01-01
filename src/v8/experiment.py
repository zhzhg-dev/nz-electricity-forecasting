"""Calendar-first four-arm replication of the UNI +6 h, 12 h gap experiment."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.models.demand_v2 import SLOT, boundary
from src.models.registry import HISTORY
from src.v6 import long_gap, long_gap_train
from src.v7 import years
from src.v8 import local, solar

ARMS = ("D01", "D00", "D11", "D10")  # seed 80127, fixed in the design file
GAP = years.DELAY
LEAD = long_gap.LEAD


def calendar(demand, year):
    """Input eligibility never reads the target. Fallback is assessed even if y is missing."""
    idx = demand.index
    if (len(idx) == 0 or str(idx.tz) != "UTC" or not idx.equals(
            pd.date_range(idx[0], idx[-1], freq=SLOT)) or not idx.equals(idx.floor(SLOT))
            or (demand < 0).any() or np.isinf(demand.to_numpy()).any()):
        raise ValueError("expected a regular UTC demand grid with finite nonnegative MW or NaN")
    start, stop = boundary(f"{year}-01-01"), boundary(f"{year}-12-01")
    issues = pd.date_range(start, stop-LEAD*SLOT, freq=SLOT, inclusive="left")
    i = idx.get_indexer(issues)
    if i.min() < HISTORY or i.max()+LEAD >= len(idx):
        raise ValueError("missing history or incomplete schedule")
    raw = demand.to_numpy(float)
    prefix = np.r_[0, np.isnan(raw).cumsum()]
    gaps = prefix[i-GAP]-prefix[i-HISTORY]
    weekly = raw[(i+LEAD)[:, None]-336*np.arange(1, 5)]
    base = pd.DataFrame(weekly).median(axis=1).to_numpy()
    missing = np.isnan(raw[i-GAP-1])
    reason = np.select([np.isnan(base), missing, gaps > 6],
                       ["no_weekly", "missing_last", "history_gaps"], default="direct")
    return pd.DataFrame(dict(
        issue_utc=issues, cutoff_utc=issues-years.MARGIN, visible_through_utc=issues-GAP*SLOT,
        target_utc=issues+LEAD*SLOT, target_end_utc=issues+(LEAD+1)*SLOT,
        history_gaps=gaps, route=reason, weekly=base, actual_mw=raw[i+LEAD],
    )).set_index("issue_utc")


def blocks(demand, issues, raw):
    clock = local.features(demand, issues, delay=GAP)
    sun = solar.features(issues+LEAD*SLOT)
    if (not clock.index.equals(issues) or not sun.index.equals(issues+LEAD*SLOT)
            or not np.isfinite(clock.to_numpy(float)).all()
            or not np.isfinite(sun.to_numpy(float)).all()):
        raise ValueError("misaligned or incomplete time features")
    return (raw, clock.drop(columns="fallback_n").to_numpy(np.float32),
            sun.to_numpy(np.float32)), clock, sun


def matrix(parts, arm):
    if arm not in ARMS:
        raise ValueError("unplanned arm")
    selected = [parts[0]]+[v for v, bit in zip(parts[1:], arm[1:], strict=True) if bit == "1"]
    return np.column_stack(selected) if len(selected) > 1 else selected[0]


def fold(demand, year):
    panel = calendar(demand, year)
    direct = panel.route == "direct"
    issues = panel.index[direct]
    observed = panel.actual_mw.notna()
    # Reconcile keys, not just counts, with frozen V7's label-filtered sampler.
    previous, _, _, truth = long_gap_train.samples(
        demand, f"{year}-01-01", f"{year}-12-01", GAP)
    if not previous.equals(panel.index[direct & observed]):
        raise ValueError("V7 eligibility changed")
    np.testing.assert_array_equal(panel.loc[previous, "actual_mw"].to_numpy(), truth)

    end = f"{year-1}-12-24"
    past = demand.loc[demand.index < boundary(end)]
    train, x, a, y = long_gap_train.samples(past, "2023-01-01", end, GAP)
    cutoff = boundary(f"{year}-01-01")-years.MARGIN
    latest = train.max()+(LEAD+1)*SLOT
    if latest+years.BUFFER > cutoff or train.empty or not train.is_unique:
        raise ValueError("invalid annual training cutoff")
    train_parts, _, _ = blocks(past, train, x)
    x0, anchor = long_gap.design(demand, demand.index.get_indexer(issues), GAP)
    test_parts, clock, _ = blocks(demand, issues, x0)
    panel["fit_cutoff_utc"] = cutoff
    panel["last_train_target_end_utc"] = latest
    panel.loc[issues, "anchor"] = anchor
    panel.loc[issues, "ramp"] = x0[:, 5]
    panel.loc[issues, "local_weekly"] = clock.local_median.to_numpy()
    panel.loc[issues, "fallback_n"] = clock.fallback_n.to_numpy()
    schedule_sun = solar.features(panel.index + LEAD*SLOT)
    panel["near_sunrise"] = (abs(schedule_sun.since_sunrise_min) <= 90).to_numpy()
    panel["near_sunset"] = (abs(schedule_sun.until_sunset_min) <= 90).to_numpy()
    rows = []
    for order, arm in enumerate(ARMS, start=1):
        features = matrix(train_parts, arm)
        model = CatBoostRegressor(**years.PARAMS).fit(features, y-a)
        pred = anchor + model.predict(matrix(test_parts, arm),
                                      thread_count=years.PARAMS["thread_count"])
        if not np.isfinite(pred).all():
            raise ValueError("invalid point forecast")
        panel[arm] = panel.weekly
        panel.loc[issues, arm] = np.maximum(0., pred)
        rows.append(dict(year=year, arm=arm, run_order=order, features=features.shape[1],
                         train_n=len(train), cutoff_utc=cutoff, last_target_end_utc=latest,
                         scheduled=len(panel), issued=direct.sum(), n=len(previous)))
    return panel, pd.DataFrame(rows)
