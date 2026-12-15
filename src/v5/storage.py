"""Reproducible, price-taking battery dispatch experiment on archived nodal prices.

An action for T is committed at T-1 hour. Only its own eligible forecast can
change that action. Other half-hours use a profile frozen before the first
decision of that target day. No link to any market participant or hardware.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from src.config import PATHS
from src.ingestion.nodal_study import LAG_MINUTES, NODES, SNAPSHOT, STOP
from src.ingestion.prss import HALF_HOUR, TZ
from src.models.nodal_study import LOOKBACK, TEST, day_weights, load_panel
from src.models.prss_benchmark import HORIZON, PRICE_MATURITY, local_midnight

POWER_MW = 1.
CAPACITY_MWH = 2.
STEP = .025
EFFICIENCY = .95
WEAR = 10.
QUANTILE = .75
POLICIES = ("idle", "fixed", "profile", "prss", "risk", "oracle")
MAX_STATE = round(CAPACITY_MWH / STEP)
MAX_CHARGE = int(np.floor(POWER_MW * .5 * EFFICIENCY / STEP + 1e-10))
MAX_DISCHARGE = int(np.floor(POWER_MW * .5 / EFFICIENCY / STEP + 1e-10))
OUT = PATHS.reports
SUM_COLS = ["charge_mwh", "discharge_mwh", "gross_nzd", "wear_nzd", "net_nzd"]
DRAWS, BLOCK, SEED = 2000, 7, 5109


def energy(delta):
    """Internal state increments -> nonnegative AC import, export (MWh)."""
    return np.maximum(delta, 0)*STEP/EFFICIENCY, np.maximum(-delta, 0)*STEP*EFFICIENCY


def _action_values(next_values, prices, buffer, wear, initial):
    # Initial is either one row of all possible states (backward pass), or
    # one current state per day (forward pass). Prefer idling on exact ties.
    moves = np.r_[0, np.arange(1, MAX_CHARGE+1), -np.arange(1, MAX_DISCHARGE+1)]
    charge, discharge = energy(moves)
    reward = (prices[:, None]*(discharge - charge) - wear*discharge
              - buffer[:, None]*(charge + discharge))
    post = initial[:, :, None] + moves
    invalid = (post < 0) | (post > MAX_STATE)
    idx = np.where(invalid, MAX_STATE+1, post)
    values = next_values[np.arange(len(prices))[:, None, None], idx]
    values += reward[:, None, :]
    return values, moves


def solve(plan, current, buffer, wear=WEAR):
    """Batched finite-horizon Bellman recursion over a discrete internal MWh grid.

    The value-to-go is a function ONLY of the daily plan. At each time the
    decision uses current[:, t], never the not-yet-issued current[:, t+1:].
    Use settlement prices for both arrays ONLY for the unattainable oracle.
    """
    plan, current, buffer = (np.asarray(x, dtype=float) for x in (plan, current, buffer))
    if (plan.ndim != 2 or plan.shape != current.shape or buffer.shape != (len(plan),)
            or not plan.size or not all(np.isfinite(x).all() for x in (plan, current, buffer))
            or (buffer < 0).any() or not np.isfinite(wear) or wear < 0):
        raise ValueError("Expected finite day matrices, nonnegative buffer and wear")
    days, n = plan.shape
    # Extra sentinel state is infeasible for every period. Terminal SoC must be zero.
    value = np.full((n+1, days, MAX_STATE+2), -np.inf)
    value[n, :, 0] = 0.
    states = np.arange(MAX_STATE+1)[None, :]
    for t in range(n-1, 0, -1):
        scores, _ = _action_values(value[t+1], plan[:, t], buffer, wear, states)
        value[t, :, :-1] = scores.max(axis=-1)
    initial = np.zeros((days, 1), dtype=int)
    trajectory = np.empty((days, n), dtype=int)
    for t in range(n):
        scores, moves = _action_values(value[t+1], current[:, t], buffer, wear, initial)
        if not np.isfinite(scores.max(axis=-1)).all():
            raise ValueError("No feasible action")
        initial += moves[scores.argmax(axis=-1)]
        trajectory[:, t] = initial[:, 0]
    return trajectory


def fixed(clock):
    """NZ clock slots 00:00–01:30 plus 03:00; export from 17:00. Avoid DST gap."""
    level = np.zeros(len(clock), dtype=int)
    trajectory = np.empty(clock.shape, dtype=int)
    for t, slot in enumerate(clock.T):
        level = np.where((slot < 4) | (slot == 6), np.minimum(MAX_STATE, level+MAX_CHARGE), level)
        level = np.where((slot >= 34) & (slot < 38), np.maximum(0, level-MAX_DISCHARGE), level)
        trajectory[:, t] = level
    return trajectory


def settle(trajectory, prices, wear=WEAR):
    """Score an already committed path; reject broken energy or power constraints."""
    trajectory, prices = np.asarray(trajectory), np.asarray(prices)
    if (trajectory.shape != prices.shape or trajectory.ndim != 2 or not trajectory.size
            or not np.issubdtype(trajectory.dtype, np.signedinteger) or not np.isfinite(prices).all()
            or (trajectory[:, -1] != 0).any() or (trajectory < 0).any()
            or (trajectory > MAX_STATE).any() or not np.isfinite(wear) or wear < 0):
        raise ValueError("Invalid state, terminal energy or settlement")
    increments = np.diff(trajectory, axis=1, prepend=0)
    if (increments > MAX_CHARGE).any() or (increments < -MAX_DISCHARGE).any():
        raise ValueError("AC power limit exceeded")
    charge, discharge = energy(increments)
    gross = prices*(discharge-charge)
    cost = wear*discharge
    return dict(charge_mwh=charge, discharge_mwh=discharge, soc_mwh=trajectory*STEP,
                gross_nzd=gross, wear_nzd=cost, net_nzd=gross-cost)


def inputs(node):
    """Return a complete target grid with a frozen profile and buffer per local day."""
    data = node.reset_index(drop=True).copy()
    if (data.node.nunique() != 1 or not data.target.diff().iloc[1:].eq(HALF_HOUR).all()
            or not data.target.sub(data.issue).eq(HORIZON).all()
            or not data.run.notna().equals(data.prss.notna())
            or (data.run + pd.Timedelta(minutes=LAG_MINUTES) > data.issue).any()
            or not np.isfinite(data.final).all() or np.isinf(data.prss).any()):
        raise ValueError("Invalid price history or unavailable forecast")
    local = data.target.dt.tz_convert(TZ)
    data["date"] = local.dt.strftime("%Y-%m-%d")
    data["clock"] = local.dt.hour*2 + local.dt.minute//30
    selected = (data.target >= local_midnight(TEST)) & (data.target < local_midnight(STOP))
    days = data.loc[selected].copy()
    expected = pd.date_range(local_midnight(TEST), local_midnight(STOP),
                             freq=HALF_HOUR, inclusive="left")
    if not expected.equals(pd.DatetimeIndex(days.target)):
        raise ValueError("Require all NZ periods, including daylight-saving transitions")
    # Stop at (first target minus one hour minus seven days minus one slot), inclusive.
    first = days.loc[~days.date.duplicated()]
    end = first.index.to_numpy() - (PRICE_MATURITY + HORIZON + HALF_HOUR) // HALF_HOUR
    history = end[:, None] - np.arange(LOOKBACK)
    if history.min() < 0:
        raise ValueError("Insufficient mature price history")
    past = data.final.to_numpy()[history]
    past_clock = data.clock.to_numpy()[history]
    errors = np.abs(past - data.prss.to_numpy()[history])
    if (np.isfinite(errors).sum(axis=1) < LOOKBACK // 2).any():
        raise ValueError("Insufficient mature PRSS errors")
    buffer = np.nanquantile(errors, QUANTILE, axis=1)
    # Median in each local clock bucket; repeated hours both contribute.
    day_id = np.repeat(np.arange(len(first)), LOOKBACK)
    grouped = pd.Series(past.ravel()).groupby([day_id, past_clock.ravel()]).median()
    profiles = grouped.unstack().to_numpy()
    codes = pd.factorize(days.date, sort=True)[0]
    days["profile"] = profiles[codes, days.clock.to_numpy()]
    days["buffer"] = buffer[codes]
    days["last_history_utc"] = data.target.iloc[end[codes]].to_numpy()
    days["slots"] = days.groupby("date").target.transform("size")
    days["missing_prss"] = days.prss.isna()
    return days.rename(columns={"issue":"issue_utc", "target":"target_utc", "run":"run_utc"})


def dispatch(frame, wear=WEAR):
    """Compare all policies on the exact same observed prices, including outages."""
    keep = ["node", "date", "target_utc", "issue_utc", "run_utc", "last_history_utc",
            "prss", "missing_prss", "profile", "buffer", "final"]
    for n, rows in frame.groupby("slots"):
        # Bound peak memory of the batched recursion even for long panels.
        for start in range(0, len(rows), n*64):
            batch = rows.iloc[start:start+n*64]
            def matrix(name):
                return batch[name].to_numpy().reshape(-1, n)
            plan = matrix("profile")
            available = np.where(matrix("missing_prss"), plan, matrix("prss"))
            final = matrix("final")
            zero = np.zeros(len(plan))
            paths = {
                "idle": np.zeros_like(plan, dtype=int),
                "fixed": fixed(matrix("clock")),
                "profile": solve(plan, plan, zero, wear),
                "prss": solve(plan, available, zero, wear),
                "risk": solve(plan, available, matrix("buffer")[:, 0], wear),
                "oracle": solve(final, final, zero, wear),
            }
            for name, path in paths.items():
                ledger = settle(path, final, wear)
                yield batch[keep].assign(policy=name, **{k:v.ravel() for k,v in ledger.items()})


def simulate(panel, wear=WEAR):
    chunks = [batch for _, group in panel.groupby("node")
              for batch in dispatch(inputs(group), wear)]
    return pd.concat(chunks, ignore_index=True).sort_values(
        ["node", "target_utc", "policy"], ignore_index=True)


def daily_results(ledger):
    rows = ledger.groupby(["node", "policy", "date"], sort=True)
    sums = rows[SUM_COLS].sum()
    sums["slots"] = rows.size()
    sums["missing_prss"] = rows.missing_prss.sum()
    daily = sums.reset_index()
    all_net = daily.pivot(index=["node", "date"], columns="policy", values="net_nzd")
    if (all_net.isna().any().any() or set(all_net.columns) != set(POLICIES) or
            (all_net.max(axis=1) > all_net.oracle + 1e-7).any()):
        raise ValueError("Inconsistent matched panel or oracle bound")
    return daily


def summarize(daily):
    out = []
    weights = day_weights(daily.date.nunique(), DRAWS, BLOCK, SEED)
    for node, rows in daily.groupby("node"):
        paired = rows.pivot(index="date", columns="policy", values="net_nzd").sort_index()
        for policy, series in paired.items():
            s = rows.loc[rows.policy == policy]
            rec = dict(node=node, policy=policy, days=len(series), slots=s.slots.sum(),
                       missing_prss=s.missing_prss.sum(), loss_days=(series < -1e-8).sum(),
                       worst_day_nzd=series.min(), **s[SUM_COLS].sum().to_dict())
            for ref in ("fixed", "profile", "prss"):
                paired_diff = series.to_numpy() - paired[ref].to_numpy()
                lo, hi = np.quantile(np.einsum("ij,j->i", weights[1:], paired_diff), [.025, .975])
                rec["delta_vs_"+ref+"_nzd"] = paired_diff.sum()
                suffix = "" if ref == "fixed" else "_vs_"+ref
                rec["lo"+suffix], rec["hi"+suffix] = lo, hi
            out.append(rec)
    scores = pd.DataFrame(out)
    # Rank only implementable replay policies. The oracle is never a contender.
    candidates = scores.policy != "oracle"
    scores["rank"] = scores.net_nzd.where(candidates).groupby(scores.node).rank(
        ascending=False, method="min").astype("Int64")
    return scores.sort_values(["node", "rank"], ignore_index=True)


def run():
    panel = load_panel()
    ledger = simulate(panel)
    daily = daily_results(ledger)
    scores = summarize(daily)
    csv = dict(index=False, lineterminator="\n", float_format="%.10f")
    scores.to_csv(OUT/"v5_storage.csv", **csv)
    daily.to_csv(OUT/"v5_storage_daily.csv", **csv)
    ledger.to_csv(OUT/"v5_storage_dispatch.csv.gz", **csv,
                  compression={"method":"gzip", "mtime":0, "compresslevel":5})
    meta = dict(source_sha256=hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest(),
                start_nz=str(TEST), stop_exclusive_nz=str(STOP), nodes=NODES,
                inputs="PRSS at T-60 minutes; D+7 historical profile",
                assumed_prss_lag_minutes=LAG_MINUTES, usable_mwh=CAPACITY_MWH,
                power_mw=POWER_MW, step_mwh=STEP, efficiency_each_way=EFFICIENCY,
                wear_nzd_per_mwh_exported=WEAR, profile_slots=LOOKBACK,
                risk_abs_error_quantile=QUANTILE, bootstrap_seed=SEED,
                draws=DRAWS, block_days=BLOCK, mode="historical_simulation",
                ledger_sha256=hashlib.sha256((OUT/"v5_storage_dispatch.csv.gz").read_bytes()).hexdigest())
    (OUT/"v5_storage.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print(scores.round(2).to_string(index=False))


if __name__ == "__main__":
    run()
