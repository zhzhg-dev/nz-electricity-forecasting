"""Fit only on frozen EMI snapshots. No sensor assumptions enter the current prior."""
import json

from catboost import CatBoostRegressor, __version__
import numpy as np

from src.models.demand_v2 import boundary, read_series
from src.models.registry import HISTORY, SOURCE, digest
from src.v5 import profile, train
from src.v6 import long_gap as gap, nowcast as now

SEED = 241228


def sample(s, calibration):
    y = s.to_numpy()
    split, end = s.index.searchsorted([boundary("2025-01-01"), boundary(train.CALIBRATION_END)])
    first, stop = (split+1, end-gap.LEAD) if calibration else (HISTORY+1, split)
    i = np.repeat(np.arange(first, stop), 3)
    rng = np.random.default_rng(SEED+int(calibration))
    d = rng.integers(gap.LOW if calibration else 1, gap.HIGH+1, len(i))
    holes = np.r_[0, s.isna().cumsum()]
    keep = (np.isfinite(y[i-1]) & np.isfinite(y[i-d-1])
            & (holes[i-d]-holes[i-HISTORY] <= 6)
            & np.isfinite(y[(i-1)[:, None]-336*np.arange(1, 5)]).any(1))
    if calibration:
        target = i+gap.LEAD
        keep &= np.isfinite(y[target]) & np.isfinite(y[target[:, None]-336*np.arange(1, 5)]).any(1)
    return i[keep], d[keep]


def fit(s):
    y = s.to_numpy()
    i, d = sample(s, False)
    x, anchor = now.design(s, i, d)
    tree = CatBoostRegressor(loss_function="MAE", iterations=360, depth=7, learning_rate=.12,
                             random_seed=SEED, thread_count=3, allow_writing_files=False, verbose=120)
    tree.fit(x, y[i-1]-anchor)
    model = train.portable(tree)
    t, tail = sample(s, True)
    u, level = now.design(s, t, tail)
    np.testing.assert_allclose(profile.residual(model, u), tree.predict(u, thread_count=3),
                               atol=1e-7, rtol=0)
    innovation = y[t-1]-now.predict(model, u, level)
    version, frozen = gap.load()
    forecast = gap.predict(frozen, *gap.design(s, t, tail))[:, 1]
    error = y[t+gap.LEAD]-forecast
    # Zero-intercept linear transfer, regularized for hypothetical 50 MW noise.
    # Train on 2025 only; no 2026 test data and no measured sensor outcomes.
    bands = np.searchsorted(gap.EDGES, tail)
    gain = []
    for k in range(3):
        subset = bands == k
        if subset.sum() < 100:
            raise ValueError("insufficient_calibration")
        z = innovation[subset]
        value = (z @ error[subset]) / (z @ z + len(z)*now.NOISE_MW**2)
        gain.append(float(np.clip(value, 0., .5)))
    model["gain"] = np.array(gain)
    np.savez_compressed(now.ARTIFACT, **model)
    meta = dict(format=now.FORMAT, seed=SEED, catboost=__version__, train_rows=len(i),
                fit_end_exclusive_nz="2025-01-01", calibration_end_exclusive_nz=train.CALIBRATION_END,
                calibration_rows=np.bincount(bands).tolist(), gain=gain, noise_mw=now.NOISE_MW,
                limit_mw=now.LIMIT_MW, source_sha256=digest(SOURCE.read_bytes()),
                gap_version=version, sha256=digest(now.ARTIFACT.read_bytes()))
    now.ARTIFACT.with_suffix(".json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    now.load.cache_clear()
    return meta


if __name__ == "__main__":
    print(fit(read_series(SOURCE)))
