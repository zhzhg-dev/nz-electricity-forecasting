"""Offline only: train, calibrate, then stress-test a separate long-gap challenger."""
import json

from catboost import CatBoostRegressor, __version__
import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.demand_v2 import boundary
from src.models.forward import block_bounds, history
from src.models.registry import HISTORY, SOURCE, digest
from src.v5 import profile, train
from src.v6 import long_gap as gap

SEED = 241226
REPORT = PATHS.reports/"long_gap_replay.csv"
SCENARIOS = (8, 12, 18, 24, 30, 36)


def samples(s, start, end, delay=None):
    """Only completed targets within each split; no visibility after the last reading."""
    a, b = s.index.searchsorted([boundary(start), boundary(end)])
    i = np.arange(max(HISTORY, a), b-gap.LEAD)
    if delay is None:
        rng = np.random.default_rng(SEED+a)
        i = np.repeat(i, 3)
        d = rng.integers(gap.LOW, gap.HIGH+1, len(i))
    else:
        d = np.full(len(i), delay)
    y = s.to_numpy()
    t = i+gap.LEAD
    count = np.r_[0, s.isna().cumsum()]
    valid = (np.isfinite(y[t]) & np.isfinite(y[i-d-1])
             & (count[i-d]-count[i-HISTORY] <= 6)
             & np.isfinite(y[t[:, None]-336*np.arange(1, 5)]).any(1))
    x, base = gap.design(s, i[valid], d[valid])
    return s.index[i[valid]], x, base, y[t[valid]]


def fit(s):
    _, x, base, y = samples(s, "2023-01-01", "2025-01-01")
    _, u, anchor, actual = samples(s, "2025-01-01", train.CALIBRATION_END)
    tree = CatBoostRegressor(loss_function="MAE", depth=7, iterations=400, learning_rate=.12,
                             random_seed=SEED, thread_count=3, allow_writing_files=False, verbose=100)
    tree.fit(x, y-base)
    model = train.portable(tree)
    pred = tree.predict(u, thread_count=3)
    np.testing.assert_allclose(profile.residual(model, u), pred, atol=1e-7, rtol=0)
    errors = actual-anchor-pred
    groups = np.searchsorted(gap.EDGES, u[:, 1])
    counts = np.bincount(groups, minlength=3)
    if counts.min() < 100:
        raise ValueError("insufficient_calibration")
    model["offset"] = np.array([np.quantile(errors[groups == k], [.05, .5, .95]) for k in range(3)])
    np.savez_compressed(gap.ARTIFACT, **model)
    meta = dict(format=gap.FORMAT, catboost=__version__, seed=SEED, train_rows=len(x),
                fit_end_exclusive_nz="2025-01-01", calibration_rows=counts.tolist(),
                calibration_end_exclusive_nz=train.CALIBRATION_END, source_sha256=digest(SOURCE.read_bytes()),
                sha256=digest(gap.ARTIFACT.read_bytes()))
    gap.ARTIFACT.with_suffix(".json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")
    gap.load.cache_clear()


def replay(s):
    version, model = gap.load()
    rows = []
    for d in SCENARIOS:
        times, x, anchor, y = samples(s, "2026-01-01", "2026-12-01", delay=d)
        lo, mid, hi = gap.predict(model, x, anchor).T
        error = np.abs(mid-y)
        baseline = np.abs(x[:, 4]-y)
        left, right = block_bounds(times, error-baseline)
        rows.append(dict(tail_slots=d, n=len(y), mae_mw=error.mean(), seasonal_mae_mw=baseline.mean(),
                         paired_delta_mw=(error-baseline).mean(), block_low_mw=left, block_high_mw=right,
                         coverage=((lo <= y) & (y <= hi)).mean(), mean_width_mw=(hi-lo).mean(),
                         version=version))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    demand = history(PATHS.root/"data/snapshots")
    fit(demand)
    result = replay(demand)
    result.to_csv(REPORT, index=False, float_format="%.6f", lineterminator="\n")
    print(result.drop(columns="version").round(3).to_string(index=False))
