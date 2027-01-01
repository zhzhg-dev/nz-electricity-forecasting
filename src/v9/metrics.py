"""V9 onset notifications: score issued policies separately from ranking quality."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.models.demand_v2 import SLOT, ZONE
from src.v8 import qmetrics, rmetrics

MODELS = ("baseline", "raw", "edge", "linear", "tree")


def _audit(frame):
    if (not frame.columns.is_unique or not frame.index.equals(qmetrics._schedule())
            or not pd.DatetimeIndex(frame.target_utc).equals(frame.index + 12*SLOT)):
        raise ValueError("Expected complete ordered UTC issues and +6 h targets")
    for name in ["fitted"] + [m + "_alert" for m in MODELS]:
        if not pd.api.types.is_bool_dtype(frame[name]) or frame[name].isna().any():
            raise ValueError(f"Invalid notification or fit flag: {name}")
    y = frame.label.to_numpy(dtype=float, na_value=np.nan)
    if not (np.isnan(y) | (y == 0) | (y == 1)).all():
        raise ValueError("Expected binary onset labels or NaN")
    fitted = frame.fitted.to_numpy(bool)
    scores = frame[list(MODELS[1:])].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid onset scores")
    return y, fitted


def _loose(targets, starts, sent):
    """Credit the nearest unused pulse at 0, 30 or 60 minutes before each start."""
    unused = sent.copy()
    matched = np.zeros(len(targets), dtype=bool)
    for i in np.flatnonzero(starts):
        for j in range(i, max(-1, i-3), -1):
            if targets[i] - targets[j] != (i-j)*SLOT:
                break
            if unused[j]:
                unused[j] = False
                matched[i] = True
                break
    return matched


def _contrast(targets, starts, ref, sent):
    """Candidate minus baseline on the same known slots, including zero-event days."""
    difference = sent.astype(int) - ref.astype(int)
    caught = difference * starts
    false = difference * ~starts
    dates = targets.tz_convert(ZONE).tz_localize(None).normalize()
    # One unit per observed day, even on DST or partially observed dates.
    first = ~dates.duplicated()
    n, days = int(starts.sum()), int(first.sum())
    out = dict(days=days, starts=n, recovered=int((caught == 1).sum()),
               lost=int((caught == -1).sum()), recall_delta=caught.sum()/n if n else np.nan,
               fp_delta=int(false.sum()),
               false_per_100_days_delta=100*false.sum()/days if days else np.nan)
    for prefix, denominator, delta in (("recall", starts, caught), ("fp100", first, 100*false)):
        ci = rmetrics._start_uncertainty(targets, denominator.astype(int), delta)
        out.update({prefix + "_" + key: value for key, value in ci.items()})
    return out


def _scores(truth, p, model, prefix=""):
    ap = average_precision_score(truth, p) if truth.any() else np.nan
    brier = np.mean((p-truth)**2) if model in ("tree", "linear") and len(p) else np.nan
    return {prefix + "n": len(p), prefix + "starts": int(truth.sum()),
            prefix + "average_precision": ap, prefix + "brier": brier}


def evaluate(frame):
    """2025 development and 2026 evaluation never share summary or bootstrap rows.

    Alerts and scores use every labelled target, including fallback routes.
    Also report scores on the common fitted and labelled subset. Loose matches are
    diagnostic; they never remove a false alarm from the exact-slot evaluation.
    """
    y, fitted = _audit(frame)
    targets = pd.DatetimeIndex(frame.target_utc)
    actual, starts = np.isfinite(y), y == 1
    sent = {m: frame[m + "_alert"].to_numpy(bool) for m in MODELS}
    loose = {m: _loose(targets, starts, v) for m, v in sent.items()}
    alerts, scores, contrasts, controls = [], [], [], []
    for period, mask in qmetrics._periods(targets):
        if period in ("all", "winter"):
            continue
        use = mask & actual
        ranked = use & fitted
        days = targets[use].tz_convert(ZONE).normalize().nunique()
        n = int(starts[use].sum())
        for model, pulse in sent.items():
            key = dict(year=int(period[:4]), period=period, model=model)
            tp = int((pulse & starts & use).sum())
            fp = int((pulse & ~starts & use).sum())
            missed = n - tp
            alerts.append(dict(
                **key, scheduled=int(mask.sum()), n=int(use.sum()), days=days, starts=n,
                fitted_n=int(ranked.sum()), alerts=int(pulse[mask].sum()),
                fitted_starts=int(starts[ranked].sum()), fitted_tp=int((pulse & ranked & starts).sum()),
                fitted_fp=int((pulse & ranked & ~starts).sum()),
                false_per_10000_slots=10000*fp/use.sum() if use.any() else np.nan,
                unknown_alerts=int((pulse & mask & ~actual).sum()), tp=tp, fp=fp, missed=missed,
                precision=tp/(tp+fp) if tp+fp else np.nan, recall=tp/n if n else np.nan,
                f1=2*tp/(2*tp+fp+missed) if n+fp else np.nan,
                false_per_100_days=100*fp/days if days else np.nan,
                loose_hits=int(loose[model][use].sum())))
            if model == "baseline":
                continue
            p = frame[model].to_numpy(float)
            scores.append(dict(**key, **_scores(starts[use], p[use], model),
                               **_scores(starts[ranked], p[ranked], model, "fitted_")))
            if period == str(key["year"]):
                change = _contrast(targets[use], starts[use], sent["baseline"][use], pulse[use])
                contrasts.append(dict(**key, **change))
                if model != "raw":
                    same = _contrast(targets[use], starts[use], sent["raw"][use], pulse[use])
                    controls.append(dict(**key, **same))
    return dict(alerts=pd.DataFrame(alerts), scores=pd.DataFrame(scores),
                contrasts=pd.DataFrame(contrasts), vs_raw=pd.DataFrame(controls))
