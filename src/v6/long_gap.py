"""Six-hour UNI research estimates. Never a V5 issuance or substitute observation."""
from functools import lru_cache
from io import BytesIO
import json

import numpy as np

from src.config import PATHS
from src.models.registry import HISTORY, digest
from src.v5 import profile

ARTIFACT = PATHS.models/"v6_long_gap.npz"
FORMAT = "uni-6h-long-gap-v1"
LEAD = 12
LOW, HIGH = 8, 36
EDGES = [12, 24]


def design(s, i, d):
    """Latest allowed index j=i-d-1. Yesterday's target is hidden if more recent."""
    i, d = np.broadcast_arrays(np.atleast_1d(i), np.atleast_1d(d))
    if (d < LOW).any() or (d > HIGH).any():
        raise ValueError("outside_long_gap_support")
    x, anchor = profile.lag_features(s, i, LEAD, d, max_tail=HIGH)
    j, t = i-d-1, i+LEAD
    previous = s.to_numpy(dtype=float)[np.minimum(j, t-48)]
    visible = (t-48 <= j) & np.isfinite(previous)
    extra = np.column_stack([visible, np.where(visible, previous-anchor, 0.)])
    return np.column_stack([x, extra]).astype("float32"), anchor


@lru_cache(maxsize=1)
def load():
    raw = ARTIFACT.read_bytes()
    meta = json.loads(ARTIFACT.with_suffix(".json").read_bytes())
    version = digest(raw)
    if meta["sha256"] != version or meta["format"] != FORMAT:
        raise ValueError("long_gap_model_mismatch")
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        return version, dict(z)


def predict(model, x, anchor):
    center = anchor + profile.residual(model, x)
    offsets = model["offset"][np.searchsorted(EDGES, x[:, 1])]
    quantiles = np.maximum(0., center[:, None]+offsets)
    if not np.isfinite(quantiles).all() or (np.diff(quantiles, axis=1) < 0).any():
        raise ValueError("invalid_long_gap_output")
    return quantiles


def estimate(loads, cutoff):
    info = profile.clock_info(loads, cutoff)
    d = info["tail_slots"]
    if not LOW <= d <= HIGH or info["interior_gaps"] > 6:
        return None
    # A sparse gap can remove every weekly comparator even with <=6 missing slots.
    if loads.iloc[HISTORY+LEAD-336*np.arange(1, 5)].isna().all():
        return None
    x, anchor = design(loads, HISTORY, d)
    version, model = load()
    lo, mid, hi = predict(model, x, anchor)[0]
    return dict(version=version, tail_slots=d, last_end_utc=info["last_end_utc"],
                seasonal_mw=float(x[0, 4]), p05=float(lo), p50=float(mid), p95=float(hi))
