"""Paired counterfactual replay and interval diagnostics. No model promotion."""
import argparse
import json
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from src.config import PATHS
from src.models.demand_v2 import HORIZON_STEPS, SLOT, ZONE
from src.models.forward import block_bounds, history
from src.models.registry import HISTORY, digest
from src.v4.features import design
from src.v4.model import ALPHAS, FIELDS, THRESHOLD, distribution, predict_candidate
from src.v4.release import STORE, load_candidate, verify
from src.v4.stack import EXPERTS, fit_stack, route
from src.v4.train import slices

OUT = PATHS.reports
ROWS = OUT / "v4_predictions.csv.gz"
REFERENCE = PATHS.processed / "forward_predictions.csv.gz"
POINT = ["policy_mw", "ramp", "p50", "net", "fixed", "gate"]


def wis(y, q):
    diff = np.asarray(y)[:, None] - np.asarray(q)
    return 2 * np.maximum(ALPHAS * diff, (ALPHAS-1)*diff).mean(axis=1)


def adaptive(issues, ends, y, raw, delay, initial, gain=.01):
    """Online log-radius controller. Feedback only after delayed interval completion.

    Keep raw forecasts fixed. Use errors of the intervals actually emitted.
    This is a bounded heuristic, not a finite-sample coverage guarantee.
    """
    right = pd.DatetimeIndex(ends).searchsorted(pd.DatetimeIndex(issues)-delay*SLOT, side="right")
    if (right > np.arange(len(y))).any() or (np.diff(right) < 0).any():
        raise ValueError("Invalid delayed feedback")
    lower, upper = raw[:, 0], raw[:, -1]
    widths = np.maximum(1., (upper-lower)/2)
    center = (lower + upper)/2
    radius = np.empty(len(y))
    log_scale = 0.
    j = 0
    for k, stop in enumerate(right):
        while j < stop:
            miss = abs(y[j]-center[j]) > radius[j]
            log_scale = max(-1., min(1., log_scale + gain*(float(miss)-.1)))
            j += 1
        radius[k] = (widths[k]+initial)*np.exp(log_scale)
    return np.maximum(0, center-radius), center+radius


def replay(bundle, stack, loads):
    ref = pd.read_csv(REFERENCE, parse_dates=["issue_utc", "target_start_utc", "target_end_utc"])
    cols = ["split", "issue_utc", "target_start_utc", "target_end_utc", "horizon_hours", "actual_mw"]
    for h in HORIZON_STEPS:
        ref_h = ref.loc[ref.horizon_hours == h/2].sort_values("issue_utc").reset_index(drop=True)
        i = loads.index.get_indexer(ref_h.issue_utc)
        y = ref_h.actual_mw.to_numpy()
        np.testing.assert_allclose(loads.to_numpy()[i+h], y, atol=1e-6, rtol=0)
        if not (ref_h.issue_utc + h*SLOT).equals(ref_h.target_start_utc):
            raise ValueError("Mismatched target grid")
        for d in range(8):
            x = design(loads, i, h, d)
            if (x.delay != d).any():
                raise ValueError("Unexpected missing tail")
            q, risk, raw, logit = distribution(bundle, x)
            frame = ref_h[cols].copy()
            frame["delay_slots"] = d
            frame["policy_mw"] = x.seasonal if d else ref_h.blend_mw
            frame["ramp"] = x.ramp
            frame[list(FIELDS)] = q
            frame["risk"] = risk
            frame["raw_risk"] = expit(logit)
            frame["raw_lo"], frame["raw_hi"] = raw[:, 0], raw[:, -1]
            frame["adaptive_lo"], frame["adaptive_hi"] = adaptive(
                frame.issue_utc, frame.target_end_utc, y, raw, d, bundle["offset"][h])
            frame["net"], frame["fixed"], frame["gate"], w = route(stack, x, q[:, 3])
            frame[["weight_"+k for k in EXPERTS]] = w
            yield frame


def elapsed_dm(issues, delta, max_lag=336):
    """Two-sided HAC mean-loss test. Explicit half-hour grid across embargo gaps."""
    idx = pd.DatetimeIndex(issues)
    slots = np.asarray((idx-idx.min()) / SLOT, int)
    residual = np.zeros(int(slots.max())+1)
    residual[slots] = delta - delta.mean()
    autocov = residual @ residual
    for lag in range(1, min(len(residual), max_lag+1)):
        autocov += 2 * (1-lag/(max_lag+1)) * (residual[lag:] @ residual[:-lag])
    return float(2*norm.sf(abs(delta.sum())/np.sqrt(autocov))) if autocov > 0 else 1.


def holm(values):
    p = np.array(values)
    order = np.argsort(p)
    corrected = np.empty_like(p, dtype=float)
    corrected[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    return corrected


def metrics(frame, period, full=False):
    y = frame.actual_mw.to_numpy()
    high = y >= THRESHOLD
    err = frame[POINT].to_numpy() - y[:, None]
    losses = np.abs(err)
    row = dict(period=period, horizon_hours=frame.horizon_hours.iloc[0],
               delay_slots=frame.delay_slots.iloc[0], n=len(y), high_n=int(high.sum()))
    row.update({k+"_mae": v for k,v in zip(POINT, losses.mean(axis=0))})
    delta = losses[:, 2] - losses[:, 0]
    row["delta"] = delta.mean()
    row["lo"], row["hi"] = block_bounds(frame.target_start_utc, delta)
    if full:
        row["dm_p"] = elapsed_dm(frame.issue_utc, delta)
    for k in EXPERTS:
        row["weight_"+k] = frame["weight_"+k].mean()
    row.update(bias=err[:,2].mean(), high_mae=losses[high, 2].mean() if high.any() else np.nan,
               high_bias=err[high, 2].mean() if high.any() else np.nan,
               raw_brier=((frame.raw_risk-high)**2).mean(),
               brier=((frame.risk-high)**2).mean(),
               ap=average_precision_score(high, frame.risk) if high.any() else np.nan,
               wis=wis(y,frame[list(FIELDS)]).mean())
    for name, lo, hi in (("raw", "raw_lo", "raw_hi"), ("v4", "p05", "p95"),
                          ("adaptive", "adaptive_lo", "adaptive_hi")):
        width = frame[hi]-frame[lo]
        covered = (frame[lo] <= y) & (frame[hi] >= y)
        row[name+"_coverage"] = covered.mean()
        row[name+"_width"] = width.mean()
        row[name+"_high_coverage"] = covered[high].mean()
        row[name+"_is90"] = (width + 20*((frame[lo]-y).clip(lower=0)
                                        + (y-frame[hi]).clip(lower=0))).mean()
    return row


def summarize(frames):
    out = []
    for frame in frames:
        winter = frame.target_start_utc.dt.tz_convert(ZONE).dt.month.isin([6,7,8])
        out.append(metrics(frame, "Jan–Nov 2026", True))
        out.append(metrics(frame[winter], "Winter 2026"))
        for split, part in frame.groupby("split"):
            out.append(metrics(part, split))
    scores = pd.DataFrame(out)
    tested = scores.dm_p.notna()
    scores.loc[tested, "holm_p"] = holm(scores.loc[tested, "dm_p"])
    return scores


def timings(key, bundle, loads):
    start = perf_counter()
    verify(key)
    load_s = perf_counter()-start
    times = []
    for k in range(51):
        x = loads.iloc[-HISTORY:].copy()
        x.iloc[-5:] = np.nan
        start = perf_counter()
        predict_candidate(bundle, x)
        times.append(1000*(perf_counter()-start))
    return dict(verified_deserialization_seconds=load_s, warm_requests=50,
                warm_median_ms=np.median(times[1:]), warm_p95_ms=np.quantile(times[1:], .95))


def record_tracking(meta, scores):
    import mlflow
    mlflow.set_tracking_uri((PATHS.interim/"mlruns").resolve().as_uri())
    mlflow.set_experiment("uni-delays")
    with mlflow.start_run(run_name=meta["version"][:12]):
        mlflow.log_params(meta["training"]["params"])
        mlflow.set_tags({"shadow": meta["version"], "test": meta["reference_sha256"]})
        mlflow.log_metrics(scores.drop(labels=["period"]).to_dict())
        for name in ("v4_metrics.csv", "v4_study.json", "v4_trials.csv"):
            mlflow.log_artifact(str(OUT/name))


def run(track):
    key, bundle = load_candidate()
    manifest = json.loads((STORE / key / "manifest.json").read_bytes())
    parts = slices()
    stack = fit_stack(bundle, parts[0], parts[2])
    loads = history(PATHS.root / "data/snapshots")
    frames = list(replay(bundle, stack, loads))
    scores = summarize(frames)
    scores.to_csv(OUT/"v4_metrics.csv", index=False, float_format="%.10g")
    primary = scores[(scores.period == "Jan–Nov 2026") & (scores.horizon_hours == 6)
                     & (scores.delay_slots == 5)].iloc[0]
    print(primary.to_string(), flush=True)
    rows = pd.concat(frames, ignore_index=True).filter(regex=r"^(?!weight_|raw_|adaptive_)")
    rows.to_csv(ROWS, index=False, float_format="%.7f", lineterminator="\n",
                compression={"method":"gzip", "mtime":0, "compresslevel":5})
    meta = dict(version=key, training=manifest["training"], runtime=manifest["runtime"],
                offsets=bundle["offset"], reference_sha256=digest(REFERENCE.read_bytes()),
                rows=len(rows), cases_sha256=digest(ROWS.read_bytes()),
                cpu=platform.processor(), platform=platform.system(), python=platform.python_version(),
                stack=dict(zip(EXPERTS, stack[1])), performance=timings(key, bundle, loads))
    (OUT/"v4_study.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print(meta["performance"])
    if track:
        record_tracking(meta, primary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", action="store_true", help="Record in local MLflow store")
    with threadpool_limits(limits=1):
        run(parser.parse_args().track)
