"""Fit with CatBoost; ship numeric arrays, not a Python object or arbitrary code."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from catboost import CatBoostRegressor, __version__

from src.models.demand_v2 import boundary, read_series, SLOT
from src.models.registry import HISTORY, SOURCE, digest
from src.v5.profile import ARTIFACT, LEVELS, bucket, matrix, residual

SEED = 51215
CALIBRATION_END = "2025-12-24"  # exclusive NZ midnight: D+7 plus one day of separation


def samples(s, start, end, seed, repeats):
    rng = np.random.default_rng(seed)
    a, b = s.index.searchsorted([boundary(start), boundary(end)])
    i = np.repeat(np.arange(max(HISTORY, a), b), repeats)
    h = rng.integers(0, 49, len(i))
    d = rng.integers(0, 13, len(i))
    keep = i+h < b
    i, h, d = i[keep], h[keep], d[keep]
    y = s.to_numpy()
    count = np.r_[0, s.isna().cumsum()]
    keep = (np.isfinite(y[i+h]) & np.isfinite(y[i-d-1])
            & (count[i-d] - count[i-HISTORY] <= 6)
            & np.isfinite(y[(i+h)[:,None]-336*np.arange(1,5)]).any(1))
    x, anchor = matrix(s, i[keep], h[keep], d[keep])
    return x, y[(i+h)[keep]]-anchor, anchor


def portable(tree):
    with TemporaryDirectory() as temp:
        p = Path(temp)/"model.json"
        tree.save_model(str(p), format="json")
        data = json.loads(p.read_bytes())
    scale, (bias,) = data["scale_and_bias"]
    trees = data["oblivious_trees"]
    depth = max(len(t["splits"]) for t in trees)
    feature = np.zeros((len(trees), depth), dtype=np.int16)
    border = np.full(feature.shape, np.inf, dtype=np.float32)
    leaves = np.zeros((len(trees), 2**depth))
    for n, t in enumerate(trees):
        for k, split in enumerate(t["splits"]):
            if split["split_type"] != "FloatFeature":
                raise ValueError("Unsupported tree")
            feature[n,k] = split["float_feature_index"]
            border[n,k] = split["border"]
        leaves[n, :len(t["leaf_values"])] = t["leaf_values"]
    return dict(feature=feature, border=border, leaves=leaves, scale=scale, bias=bias)


def calibrate(x, point, errors):
    group = bucket(x, point)
    scores = []
    for k in range(72):
        mask = group == k
        if mask.sum() < 100:
            mask = group//3 == k//3
        scores.append(np.sort(errors[mask]))
    size = np.array([len(v) for v in scores])
    if size.min() < 100:
        raise ValueError("Insufficient calibration data")
    packed = np.zeros((72, size.max()))
    for k, v in enumerate(scores):
        packed[k,:len(v)] = v
    return dict(scores=packed, size=size,
                offset=np.array([np.quantile(v, LEVELS) for v in scores]))


def run():
    digest_in = digest(SOURCE.read_bytes())
    if digest_in != json.loads(SOURCE.with_suffix(".manifest.json").read_text())["sha256"]:
        raise ValueError("Training snapshot mismatch")
    s = read_series(SOURCE).asfreq(SLOT)
    x, y, _ = samples(s,"2023-01-01","2025-01-01",SEED,6)
    u, v, ref = samples(s,"2025-01-01",CALIBRATION_END,SEED+1,6)
    print("Fit and calibration rows:",len(y),len(v),flush=True)
    tree = CatBoostRegressor(loss_function="MAE", depth=7, iterations=400, learning_rate=.12,
                             thread_count=4, random_seed=SEED, allow_writing_files=False, verbose=100)
    tree.fit(x,y)
    arrays = portable(tree)
    pred = tree.predict(u,thread_count=4)
    np.testing.assert_allclose(residual(arrays, u), pred, atol=1e-7, rtol=0)
    arrays.update(calibrate(u, pred+ref, v-pred))
    np.savez_compressed(ARTIFACT, **arrays)
    info = dict(region="UNI", train_rows=len(y), calibration_rows=len(v), catboost=__version__,
                calibration_end_exclusive_nz=CALIBRATION_END, seed=SEED,
                source_sha256=digest_in, sha256=digest(ARTIFACT.read_bytes()))
    ARTIFACT.with_suffix(".json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf8")
    print(info)


if __name__ == "__main__":
    run()
