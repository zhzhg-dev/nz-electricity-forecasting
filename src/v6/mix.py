"""A delayed-feedback, daily probability mixture for UNI high-load warnings.

This is an offline, prequential replay of archived probabilities. No issue is
changed, and no charge, physical response or user notification is generated.
"""
from __future__ import annotations

import json
from importlib.metadata import version

import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.demand_v2 import SLOT, ZONE, boundary
from src.models.forward import DATES, block_bounds, history
from src.models.registry import digest
from src.v5 import weather

OUT = PATHS.reports
PRIMARY = OUT / "v5_primary.csv.gz"
CASES = OUT / "v6_mix_predictions.csv.gz"
SCORES = OUT / "v6_mix.csv"
BINS = OUT / "v6_mix_reliability.csv"
RECORD = OUT / "v6_mix_run.json"
EXPERTS = ("weather", "v4", "profile")
RISKS = ["risk_" + k for k in EXPERTS]
WEIGHTS = ["w_" + k for k in EXPERTS]
MODELS = (*EXPERTS, "equal", "dynamic")
THRESHOLD, CUTOFF = 1836., .20
WINDOW = pd.Timedelta(days=60)
BUFFER = pd.Timedelta(days=7)
MARGIN = pd.Timedelta(minutes=5)
LEAD = 12*SLOT
ETA, SHRINK = 2., .10


def panel():
    """Fail closed on mismatched arms; evaluate no additional bridge periods."""
    grid = pd.DatetimeIndex(np.concatenate([
        pd.date_range(boundary(a), boundary(b)-LEAD, freq=SLOT, inclusive="left").to_numpy()
        for a, b in DATES.values()
    ]), name="issue_utc")
    truth = history(PATHS.root/"data/snapshots")
    target = grid+LEAD
    y, previous = (truth.loc[t].to_numpy() for t in (target, target-SLOT))
    if not (len(grid) == 16008 and np.isfinite(y).all() and np.isfinite(previous).all()):
        raise ValueError("Incomplete target history")
    # Evaluation only: previous state comes from the complete calendar so gaps
    # at the two archive boundaries cannot turn a continuation into a start.
    high = y >= THRESHOLD
    f = pd.DataFrame(dict(target_start_utc=target, actual_mw=y, cutoff_utc=grid-MARGIN,
                          high=high, start=high & (previous < THRESHOLD)), index=grid)
    dates = ["issue_utc", "target_start_utc"]
    profile = pd.read_csv(PRIMARY, parse_dates=dates)
    if not (profile.horizon_hours.eq(6).all() and profile.delay_slots.eq(5).all()):
        raise ValueError("Unexpected primary lead or delay")
    meta = json.loads(weather.RECORD.read_bytes())
    if (meta["sha256"][weather.CASES.name] != digest(weather.CASES.read_bytes())
            or meta["threshold_mw"] != THRESHOLD or meta["horizon_hours"] != 6
            or meta["delay_slots"] != 5 or meta["assumed_lag_hours"]["weather"] != 8):
        raise ValueError("Unexpected weather release")
    source = pd.read_csv(weather.CASES, parse_dates=dates+["cutoff_utc", "fit_utc", "init_utc"])
    weather.validate(source)
    for expert, field in zip(EXPERTS, RISKS, strict=True):
        arm = profile if expert == "profile" else source[source.model == expert]
        a = arm.set_index("issue_utc", verify_integrity=True).sort_index()
        if (not a.index.equals(grid) or not a.target_start_utc.equals(f.target_start_utc)
                or not np.array_equal(a.actual_mw, y)):
            raise ValueError(f"Unmatched {expert} grid or actual")
        f[field] = a.risk
    return f.reset_index()


def mix(frame):
    """Only labels in (fit − 60d − D+7, fit − D+7] by target END can affect weights."""
    f = frame.copy()
    issues = pd.DatetimeIndex(f.issue_utc)
    if (not len(f) or issues.tz is None or not issues.is_monotonic_increasing
            or issues.has_duplicates or not issues.equals(issues.floor(SLOT))
            or not (f.target_start_utc == issues+LEAD).all()
            or not (f.cutoff_utc == issues-MARGIN).all()):
        raise ValueError("Invalid chronological panel")
    probs = f[RISKS].to_numpy(float)
    if (not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any()
            or not np.isfinite(f.actual_mw).all()):
        raise ValueError("Invalid risks or labels")
    fit = issues.tz_convert(ZONE).normalize().tz_convert("UTC")-MARGIN
    ends = issues+LEAD+SLOT
    # No future loss enters an earlier cumulative sum. Decisions on the same
    # Auckland issue date share a fit, including 46- and 50-period dates.
    mature = fit-BUFFER
    left = ends.searchsorted(mature-WINDOW, side="right")
    right = ends.searchsorted(mature, side="right")
    labels = (f.actual_mw.to_numpy() >= THRESHOLD)[:, None]
    cumulative = np.vstack([np.zeros(len(EXPERTS)), np.cumsum((probs-labels)**2, axis=0)])
    logits = -ETA*(cumulative[right]-cumulative[left])
    raw = np.exp(logits-logits.max(axis=1, keepdims=True))
    w = (1-SHRINK)*raw/raw.sum(axis=1, keepdims=True) + SHRINK/len(EXPERTS)
    f["fit_utc"] = fit
    f["mature_n"] = right-left
    f["latest_mature_end_utc"] = ends.take(right-1).where(right > left)
    f[WEIGHTS] = w
    f["risk_equal"] = probs.mean(axis=1)
    f["risk_dynamic"] = np.sum(w*probs, axis=1)
    return f


def losses(f, model):
    risk = f["risk_"+model].to_numpy()
    high = f.high.to_numpy(bool)
    alarm = risk >= CUTOFF
    return alarm, (risk-high)**2, 4*(high & ~alarm) + (alarm & ~high).astype(int)


def score(cases):
    metrics, calibration = [], []
    winter = cases.target_start_utc.dt.tz_convert(ZONE).dt.month.isin([6, 7, 8])
    for period, f in (("Jan–Nov 2026", cases), ("Winter 2026", cases[winter])):
        _, b_ref, loss_ref = losses(f, "weather")
        high = f.high.to_numpy(bool)
        start = f.start.to_numpy(bool)
        for model in MODELS:
            risk = f["risk_"+model].to_numpy()
            alarm, b, loss = losses(f, model)
            db, dl = b-b_ref, (loss-loss_ref)*1000
            b_low, b_high = block_bounds(f.target_start_utc, db)
            l_low, l_high = block_bounds(f.target_start_utc, dl)
            metrics.append(dict(period=period, model=model, n=len(f), high_n=high.sum(),
                                alerts=alarm.sum(), tp=(alarm & high).sum(),
                                fp=(alarm & ~high).sum(), fn=(~alarm & high).sum(),
                                starts=start.sum(), caught=(alarm & start).sum(),
                                missed=(~alarm & start).sum(), loss=loss.sum(), brier=b.mean(),
                                delta_brier=db.mean(), brier_lo=b_low, brier_hi=b_high,
                                delta_loss_1k=dl.mean(), loss_lo_1k=l_low, loss_hi_1k=l_high))
            # Fixed deciles: left-inclusive, 1.0 belongs to the final bin.
            groups = np.minimum((risk*10).astype(int), 9)
            for k in range(10):
                sel = groups == k
                calibration.append(dict(period=period, model=model, lower=k/10, upper=(k+1)/10,
                                        n=sel.sum(), high_n=high[sel].sum(),
                                        predicted=risk[sel].mean() if sel.any() else None,
                                        observed=high[sel].mean() if sel.any() else None))
    return pd.DataFrame(metrics), pd.DataFrame(calibration)


def run():
    f = mix(panel())
    scores, calibration = score(f)
    # Round-trip binary floats so reading the ledger cannot move a marginal alert.
    kwargs = dict(index=False, float_format="%.17g", lineterminator="\n")
    f.to_csv(CASES, compression={"method":"gzip", "mtime":0}, **kwargs)
    scores.to_csv(SCORES, **kwargs)
    calibration.to_csv(BINS, **kwargs)
    meta = dict(experts=EXPERTS, eta=ETA, shrink=SHRINK, days=WINDOW.days,
                label_buffer_days=BUFFER.days, issue_margin_minutes=5,
                threshold_mw=THRESHOLD, cutoff=CUTOFF, delay_slots=5, horizon_hours=6,
                bootstrap=dict(seed=20261214, days=7, draws=2000),
                runtime={p:version(p) for p in ("pandas", "numpy")},
                sha256={p.name:digest(p.read_bytes()) for p in (weather.CASES, PRIMARY, CASES)})
    RECORD.write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")
    print(scores.round(7).to_string(index=False))


if __name__ == "__main__":
    run()
