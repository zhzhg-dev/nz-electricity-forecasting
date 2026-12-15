"""Frozen distribution and independently calibrated exceedance model."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from src.models.demand_v2 import HORIZON_STEPS, SLOT
from src.models.registry import HISTORY
from src.v4.features import design

ALPHAS = np.array([.05, .10, .25, .50, .75, .90, .95])
FIELDS = ("p05", "p10", "p25", "p50", "p75", "p90", "p95")
THRESHOLD = 1836


def raw(bundle, x):
    q = bundle["model"].predict(x, thread_count=3) + x.ramp.to_numpy()[:, None]
    logits = bundle["event"].predict(x, prediction_type="RawFormulaVal", thread_count=3)
    return np.sort(q, axis=1).clip(0), logits


def calibrate(bundle, validation, calibration):
    x, y = validation
    _, logits = raw(bundle, x)
    bundle["platt"] = LogisticRegression().fit(logits[:, None], y >= THRESHOLD)
    x, y = calibration
    q, _ = raw(bundle, x)
    bundle["offset"] = {}
    scores = np.maximum(q[:, 0]-y, y-q[:, -1])
    for lead in HORIZON_STEPS:
        a = scores[x.lead == lead]
        rank = min(len(a), int(np.ceil(.9 * (len(a)+1))))
        # Expansion only: keep inner quantiles and their order intact.
        bundle["offset"][lead] = max(0., float(np.sort(a)[rank-1]))
    return bundle


def distribution(bundle, x):
    raw_q, logits = raw(bundle, x)
    risk = bundle["platt"].predict_proba(logits[:, None])[:, 1]
    pad = x.lead.map(bundle["offset"]).to_numpy()
    q = raw_q.copy()
    q[:, 0] = np.maximum(0, q[:, 0] - pad)
    q[:, -1] += pad
    if not (np.isfinite(q).all() and np.isfinite(risk).all()):
        raise ValueError("Invalid forecast distribution")
    return q, risk, raw_q, logits


def predict_candidate(bundle, loads):
    if (len(loads) != HISTORY or loads.index.tz is None or loads.index.hasnans
            or np.isinf(loads).any() or (loads < 0).any() or loads.isna().sum() > 12
            or loads.iloc[-8:].isna().all()):
        raise ValueError("Unusable UNI history")
    loads = loads.tz_convert("UTC")
    issue = loads.index[-1]+SLOT
    if issue != issue.floor(SLOT) or not loads.index.equals(
            pd.date_range(issue - HISTORY*SLOT, periods=HISTORY, freq=SLOT)):
        raise ValueError("Unaligned history")
    x = design(loads, HISTORY, HORIZON_STEPS, 0)
    with threadpool_limits(limits=1, user_api="blas"):
        q, risk, _, _ = distribution(bundle, x)
    return [dict(horizon_hours=h/2, target_start_utc=(issue+h*SLOT).isoformat(),
                 risk=float(risk[k]), **dict(zip(FIELDS, q[k].tolist())))
            for k, h in enumerate(HORIZON_STEPS)]
