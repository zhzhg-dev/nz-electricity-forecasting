"""Private research nowcast for the half-hour ending at issue. No sensor imputation."""
from functools import lru_cache
from io import BytesIO
import json

import numpy as np

from src.config import PATHS
from src.models.registry import digest
from src.v5 import profile
from src.v6 import long_gap as gap

ARTIFACT = PATHS.models/"v6_nowcast.npz"
FORMAT = "uni-current-interval-v1"
MODEL_ID = "uni-grid-innovation-v1"
NOISE_MW = 50.
LIMIT_MW = 150.


def design(s, i, d):
    """For target i-1 move the origin back a slot AND shorten the hidden tail."""
    i, d = np.broadcast_arrays(np.atleast_1d(i), np.atleast_1d(d))
    if (d < 1).any() or (d > gap.HIGH).any():
        raise ValueError("outside_nowcast_support")
    return profile.lag_features(s, i-1, 0, d-1, max_tail=gap.HIGH-1)


@lru_cache(maxsize=1)
def load():
    raw = ARTIFACT.read_bytes()
    meta = json.loads(ARTIFACT.with_suffix(".json").read_bytes())
    version = digest(raw)
    if (meta["sha256"] != version or meta["format"] != FORMAT
            or meta["gap_version"] != gap.load()[0]):
        raise ValueError("nowcast_model_mismatch")
    with np.load(BytesIO(raw), allow_pickle=False) as arrays:
        return version, dict(arrays)


def predict(model, x, anchor):
    prior = np.maximum(0., anchor+profile.residual(model, x))
    if not np.isfinite(prior).all():
        raise ValueError("invalid_nowcast")
    return prior


def adjust(model, d, prior, signal, base):
    """Bounded carry-through of the current interval error to the six-hour target."""
    tail = np.asarray(d)
    if not np.isin(tail, range(gap.LOW, gap.HIGH+1)).all():
        raise ValueError("invalid_adjustment_tail")
    gain = model["gain"][np.searchsorted(gap.EDGES, tail)]
    change = np.clip(np.asarray(signal)-prior, -LIMIT_MW, LIMIT_MW)
    result = np.maximum(0., base+gain*change)
    if not np.isfinite(result).all() or not np.isfinite(change).all():
        raise ValueError("invalid_adjustment")
    return result
