"""Frozen annual D forecasts and weather-free Q inputs, keyed by UTC issue."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.models.demand_v2 import SLOT, boundary
from src.models.registry import HISTORY
from src.v6 import long_gap, long_gap_train
from src.v7 import years
from src.v8 import experiment
from src.v8.experiment import ARMS, GAP, LEAD


def _calendar(demand, year):
    """Preserve the D schedule; append only the unscored training history."""
    original = experiment.calendar(demand, year)
    original["scored"] = year in (2025, 2026)
    if year == 2026:
        return original

    # D stops at the last November *target*. Resume six hours before December
    # and stop at the last December *issue*, even if the target is in January.
    issues = pd.date_range(original.index[-1]+SLOT, boundary(f"{year+1}-01-01"),
                           freq=SLOT, inclusive="left", name="issue_utc")
    i = demand.index.get_indexer(issues)
    if i.min() < HISTORY or i.max()+LEAD >= len(demand):
        raise ValueError("incomplete year-end issue or target grid")
    raw = demand.to_numpy(float)
    prefix = np.r_[0, np.isnan(raw).cumsum()]
    gaps = prefix[i-GAP]-prefix[i-HISTORY]
    weekly = raw[(i+LEAD)[:, None]-336*np.arange(1, 5)]
    base = pd.DataFrame(weekly).median(axis=1).to_numpy()
    route = np.select([np.isnan(base), np.isnan(raw[i-GAP-1]), gaps > 6],
                      ["no_weekly", "missing_last", "history_gaps"], default="direct")
    extra = pd.DataFrame(dict(
        cutoff_utc=issues-years.MARGIN, visible_through_utc=issues-GAP*SLOT,
        target_utc=issues+LEAD*SLOT, target_end_utc=issues+(LEAD+1)*SLOT,
        history_gaps=gaps, route=route, weekly=base, actual_mw=raw[i+LEAD], scored=False,
    ), index=issues)
    return pd.concat([original, extra], verify_integrity=True)


def _context(arm, base, x, clock, sun):
    """V7 long.inputs with this arm's OOT estimate, never V6 calibrated offsets."""
    context = pd.DataFrame(dict(
        base=base, weekly=base-x[:, 4], ramp=base-x[:, 5], holiday=x[:, 14],
        weekend=x[:, 12] >= 5, sin=x[:, 15], cos=x[:, 16], volatility=x[:, 10],
    ), index=clock.index)
    if arm[1] == "1":
        context = context.join(clock.drop(columns="fallback_n"))
    if arm[2] == "1":
        # experiment.blocks checks the target index before relabelling by issue.
        context = context.join(sun.set_axis(clock.index))
    if not np.isfinite(context.to_numpy(float)).all():
        raise ValueError("non-finite Q context")
    return context


def _annual(demand, year):
    panel = _calendar(demand, year)
    issues = panel.index[panel.route == "direct"]  # includes missing labels
    end = f"{year-1}-12-24"
    past = demand.loc[demand.index < boundary(end)]
    train, x, a, y = long_gap_train.samples(past, "2023-01-01", end, GAP)
    cutoff = boundary(f"{year}-01-01")-years.MARGIN
    latest = train.max()+(LEAD+1)*SLOT
    if train.empty or not train.is_unique or latest+years.BUFFER > cutoff:
        raise ValueError("invalid annual training cutoff")
    train_parts, _, _ = experiment.blocks(past, train, x)
    x0, anchor = long_gap.design(demand, demand.index.get_indexer(issues), GAP)
    test_parts, clock, sun = experiment.blocks(demand, issues, x0)
    panel["fit_cutoff_utc"] = cutoff
    panel["last_train_target_end_utc"] = latest
    panel.loc[issues, "anchor"] = anchor
    panel.loc[issues, "ramp"] = x0[:, 5]
    panel.loc[issues, "local_weekly"] = clock.local_median.to_numpy()
    panel.loc[issues, "fallback_n"] = clock.fallback_n.to_numpy()
    features = {}
    for arm in ARMS:
        model = CatBoostRegressor(**years.PARAMS).fit(experiment.matrix(train_parts, arm), y-a)
        pred = anchor + model.predict(experiment.matrix(test_parts, arm),
                                      thread_count=years.PARAMS["thread_count"])
        if not np.isfinite(pred).all():
            raise ValueError("invalid point forecast")
        panel[arm] = panel.weekly
        panel.loc[issues, arm] = np.maximum(0., pred)
        features[arm] = _context(arm, panel.loc[issues, arm].to_numpy(), x0, clock, sun)
    return panel, features


def build(demand):
    """Return the complete schedule and four direct-only Q feature frames."""
    panels, contexts = zip(*(_annual(demand, year) for year in years.YEARS), strict=True)
    panel = pd.concat(panels, verify_integrity=True)
    features = {arm: pd.concat([c[arm] for c in contexts], verify_integrity=True)
                for arm in ARMS}
    return panel, features
