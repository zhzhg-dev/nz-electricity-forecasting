"""Content-addressed, operator-owned model store for the frozen UNI point service."""
import argparse
import hashlib
import io
import json
import re
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import PATHS
from src.models.demand_v2 import HORIZON_STEPS, SLOT, features, fit_tree, read_series
from src.models.neural_challenger import FIT_END, fit_neural, predict_neural

REGISTRY = PATHS.interim / "registry"
HISTORY = 4 * 336 + 1
WEIGHTS = {1: .90, 2: .90, 12: .85, 48: .65}  # Locked July–November 2025 sweep.
SOURCE = PATHS.root / "data/snapshots/uni_demand_2023_2025.csv.gz"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def runtime():
    return {name: version(name) for name in ("scikit-learn", "numpy", "pandas", "holidays", "joblib")}


def code_hashes():
    # A rollback across feature definitions also needs the matching source revision.
    return {p: digest((PATHS.root / "src" / p).read_bytes().replace(b"\r\n", b"\n"))
            for p in ("models/registry.py", "models/neural_challenger.py", "models/demand_v2.py",
                      "operations.py", "ingestion/vintages.py", "ingestion/emi.py")}


def fit():
    if digest(SOURCE.read_bytes()) != json.loads(SOURCE.with_suffix(".manifest.json").read_text())["sha256"]:
        raise ValueError("Bad training snapshot")
    demand = read_series(SOURCE).asfreq(SLOT)
    trees = {}
    with threadpool_limits(limits=1):
        neural = fit_neural(demand)
        for h in HORIZON_STEPS:
            x, y, _ = features(demand, h)
            usable = y.notna() & x.baseline_mw.notna() & (y.index + (h + 1) * SLOT <= FIT_END)
            trees[h] = fit_tree(x, y, usable, .5)
    return {"trees": trees, "neural": neural, "weights": WEIGHTS}


def predict(bundle, loads: pd.Series, *, delayed=False):
    """Forecast at the first boundary after the final input slot; no target values."""
    if (len(loads) != HISTORY or loads.index.tz is None or loads.index.hasnans
            or np.isinf(loads).any() or (loads < 0).any()
            or (loads.isna().any() and not delayed)
            or loads.isna().sum() > 12 or loads.iloc[-8:].isna().all()):
        raise ValueError(f"Expected {HISTORY} contiguous completed nonnegative UNI observations")
    issue = loads.index[-1] + SLOT
    grid = loads.reindex(loads.index.append(pd.DatetimeIndex([issue])))
    with threadpool_limits(limits=1):
        neural = predict_neural(bundle["neural"], grid, last_only=True).iloc[0]
        result = []
        for h, tree in bundle["trees"].items():
            x = features(grid, h)[0].tail(1)
            if x.baseline_mw.isna().any():
                raise ValueError("No seasonal reference")
            median = float(tree.predict(x)[0])
            result.append(dict(horizon_hours=h / 2, target_start_utc=(issue + h * SLOT).isoformat(),
                               baseline_mw=float(x.baseline_mw.iloc[0]), tree_mw=median,
                               blend_mw=float(median + bundle["weights"][h] * (neural[h] - median))))
    return result


def publish(bundle, directory=REGISTRY, *, activate_now=True):
    directory.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp) / "stage"
        stage.mkdir()
        joblib.dump(bundle, stage / "model.joblib", compress=3)
        metadata = dict(region="UNI", fit_end=FIT_END.isoformat(), weights=bundle["weights"],
                        source_sha256=digest(SOURCE.read_bytes()), runtime=runtime(),
                        code=code_hashes(),
                        model_sha256=digest((stage / "model.joblib").read_bytes()))
        raw = json.dumps(metadata, sort_keys=True).encode()
        key = digest(raw)
        (stage / "manifest.json").write_bytes(raw)
        if not (directory / key).exists():
            stage.rename(directory / key)
        if activate_now:
            activate(key, directory)
    return key


def load(directory=REGISTRY, key=None):
    """Only load from trusted local storage. A checksum is not a signature."""
    key = key if key is not None else (directory / "active").read_text().strip()
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Invalid registry ID")
    raw = (directory / key / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    blob = (directory / key / "model.joblib").read_bytes()
    if (digest(raw) != key or digest(blob) != manifest["model_sha256"]
            or manifest["runtime"] != runtime() or manifest["code"] != code_hashes()):
        raise ValueError("Registry integrity or version mismatch")
    return key, manifest, joblib.load(io.BytesIO(blob))


@lru_cache(maxsize=2)
def _cached(directory, key):
    return load(directory, key)


def current(directory=REGISTRY):
    """Re-read the atomic pointer, cache only verified immutable versions."""
    return _cached(directory, (directory / "active").read_text().strip())


def activate(key, directory=REGISTRY):
    load(directory, key)
    with TemporaryDirectory(dir=directory) as temp:
        path = Path(temp) / "active"
        path.write_text(key)
        path.replace(directory / "active")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--activate", help="Roll back to an existing verified local version")
    action.add_argument("--stage", action="store_true", help="Build without changing the pointer")
    options = parser.parse_args()
    if options.activate:
        activate(options.activate)
    else:
        print(publish(fit(), activate_now=not options.stage))
