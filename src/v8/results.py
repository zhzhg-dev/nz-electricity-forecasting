"""Paired, calendar-aware scoring on the V8 historical panel."""
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, ZONE
from src.v8 import paired
from src.v8.experiment import ARMS, LEAD

MODELS = ("D00", "D10", "D01", "D11", "weekly", "local_weekly", "ramp", "anchor")


def windows(targets):
    """28 local calendar dates starting with each 46/50-slot day."""
    nz = targets.tz_convert(ZONE)
    dates = nz.tz_localize(None).normalize()
    labels = np.full(len(dates), "", dtype=object)
    # Detect on a full calendar, independent of demand availability.
    grid = pd.date_range(dates.min(), dates.max()+pd.Timedelta(days=1), tz=ZONE, freq="D")
    for day in grid[:-1][(grid[1:]-grid[:-1]) != pd.Timedelta(days=1)]:
        d = day.tz_localize(None)
        labels[(dates >= d) & (dates < d+pd.Timedelta(days=28))] = d.strftime("%Y-%m-%d")
    return labels


def audit(panel):
    target = pd.DatetimeIndex(panel.target_utc)
    direct = panel.route.eq("direct")
    actual = panel.actual_mw.notna()
    fallback = ~direct & panel.weekly.notna()
    offered = direct | fallback
    if (not panel.index.is_unique or not panel.index.is_monotonic_increasing
            or not target.equals(panel.index+LEAD*SLOT)):
        raise ValueError("invalid shared target keys")
    for arm in ARMS:
        if (not panel[arm].notna().equals(offered)
                or not np.isfinite(panel.loc[offered, arm]).all()
                or not panel.loc[fallback, arm].equals(panel.loc[fallback, "weekly"])):
            raise ValueError("unmatched direct or fallback predictions")
    return pd.DataFrame(dict(
        schedule=1, direct=direct, fallback=fallback, unissued=~offered,
        missing_actual=~actual, eligible=actual & direct, served_scored=actual & offered,
        missing_last=panel.route.eq("missing_last"), no_weekly=panel.route.eq("no_weekly"),
        history_gaps=panel.route.eq("history_gaps"), civil_fallback_rows=panel.fallback_n.gt(0),
        civil_fallback_lookups=panel.fallback_n.fillna(0).astype(int)), index=panel.index)


def _primary(frame):
    return (frame.D10-frame.actual_mw).abs() - (frame.D00-frame.actual_mw).abs()


def _scores(frame, mask, period, *, strategy=False):
    target = pd.DatetimeIndex(frame.target_utc)
    y = frame.actual_mw
    used = mask & y.notna() & (frame.D00.notna() if strategy else frame.route.eq("direct"))
    data = frame.loc[used]
    for arm in (ARMS if strategy else MODELS):
        err = data[arm]-data.actual_mw
        if err.isna().any():
            raise ValueError("unpaired score")
        yield dict(period=period, model=arm, scheduled=int(mask.sum()), n=len(err),
                   dates=target[used].tz_convert(ZONE).normalize().nunique(),
                   mae_mw=err.abs().mean(), rmse_mw=(err**2).mean()**.5,
                   bias_mw=err.mean(), vs_D00_mw=(err.abs()-(data.D00-data.actual_mw).abs()).mean())


def contrasts(data):
    losses = data[list(ARMS)].sub(data.actual_mw, axis=0).abs()
    targets = pd.DatetimeIndex(data.target_utc)
    rows = []
    deltas = {}
    pairs = [("D10", "D00"), ("D01", "D00"), ("D11", "D10"), ("D11", "D01"),
             ("D11", "D00")]
    for candidate, reference in pairs:
        deltas[candidate+"-"+reference] = losses[candidate]-losses[reference]
    deltas["interaction"] = deltas["D11-D10"]-deltas["D01-D00"]
    for name, delta in deltas.items():
        rows.append(dict(contrast=name, n=len(data), delta_mw=delta.mean(),
                         **paired.bounds(targets, delta.to_numpy())))
    return pd.DataFrame(rows)


def evaluate(panel):
    flags = audit(panel)
    target = pd.DatetimeIndex(panel.target_utc)
    nz = target.tz_convert(ZONE)
    months = nz.strftime("%Y-%m")
    calendar = flags.groupby(months).sum().astype(int).rename_axis("month").reset_index()
    change = windows(target)
    periods = {"all": np.ones(len(panel), bool), "winter": nz.month.isin([6, 7, 8]),
               "transition": change != "", "outside": change == "",
               "morning": (nz.hour >= 6) & (nz.hour < 12),
               "evening": nz.hour >= 18}
    periods.update({str(y): nz.year == y for y in nz.year.unique()})
    periods.update({s: change == s for s in sorted(set(change)-{""})})
    periods.update({m: months == m for m in months.unique()})
    scores = [row for key, mask in periods.items() for row in _scores(panel, mask, key)]
    for key in ("near_sunrise", "near_sunset"):
        scores.extend(_scores(panel, panel[key].eq(1), key))
    served = [row for key, mask in periods.items()
              for row in _scores(panel, mask, key, strategy=True)]
    scored = panel.loc[flags.eligible]
    delta = _primary(scored)
    removed = []
    for key, mask in periods.items():
        if len(key) in (4, 10) and key[0].isdigit():
            held = delta[~mask[flags.eligible]]
            removed.append(dict(excluded=key, remaining=len(held), delta_mw=held.mean()))
    return dict(coverage=calendar, scores=pd.DataFrame(scores), strategy=pd.DataFrame(served),
                contrasts=contrasts(scored), leave_out=pd.DataFrame(removed),
                precision=paired.precision(pd.DatetimeIndex(scored.target_utc), delta.to_numpy()))


def decision(tables, panel):
    """Protocol H1 only. Historical passage cannot authorize a production change."""
    row = tables["contrasts"].set_index("contrast").loc["D10-D00"]
    scores = tables["scores"]
    by_period = scores.loc[scores.model == "D10"].set_index("period").vs_D00_mw
    improved = int((by_period[["2024", "2025", "2026"]] < 0).sum())
    direct = panel.route.eq("direct")
    change = (direct & panel.D10.notna()).mean() - (direct & panel.D00.notna()).mean()
    return pd.DataFrame([
        ("primary_mw", row.delta_mw, "<=", -1., row.delta_mw <= -1.),
        ("upper_7d_mw", row.hi_7d, "<", 0., row.hi_7d < 0.),
        ("upper_14d_mw", row.hi_14d, "<", 0., row.hi_14d < 0.),
        ("winter_mw", by_period.winter, "<=", .5, by_period.winter <= .5),
        ("outside_mw", by_period.outside, "<=", .5, by_period.outside <= .5),
        ("improved_years", improved, ">=", 2., improved >= 2),
        ("direct_rate_change", change, ">=", 0., change >= 0.),
    ], columns=["rule", "value", "operator", "threshold", "passed"])
