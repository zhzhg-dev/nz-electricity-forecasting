"""Offline training. No access to the forward snapshots or 2026 labels."""
import argparse
import json
from time import perf_counter

import numpy as np
import optuna
from catboost import CatBoostClassifier, CatBoostRegressor
from threadpoolctl import threadpool_limits

from src.config import PATHS
from src.models.registry import SOURCE, SLOT, digest, read_series
from src.v4.features import sample
from src.v4.model import THRESHOLD, calibrate
from src.v4.release import stage

SEED = 7642
COMMON = dict(random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=3)
LEVELS = "0.05,0.1,0.25,0.5,0.75,0.9,0.95"
PILOT = PATHS.reports / "v4_trials.csv"


def slices():
    if digest(SOURCE.read_bytes()) != json.loads(SOURCE.with_suffix(".manifest.json").read_text())["sha256"]:
        raise ValueError("Snapshot checksum mismatch")
    series = read_series(SOURCE).asfreq(SLOT)
    dates = ["2023-01-01", "2025-01-01", "2025-07-01", "2025-12-01", "2026-01-01"]
    return [sample(series, a, b, SEED+k) for k, (a,b) in enumerate(zip(dates, dates[1:]))]


def search(train, valid, trials):
    rng = np.random.default_rng(SEED)
    def subset(pair, size):
        x, y = pair
        j = rng.choice(len(y), size, replace=False)
        return x.iloc[j], y[j] - x.ramp.to_numpy()[j]
    x, y = subset(train, 12000)
    u, v = subset(valid, 9000)

    def objective(trial):
        params = dict(depth=trial.suggest_int("depth", 4, 7),
                      learning_rate=trial.suggest_float("learning_rate", .04, .22, log=True),
                      l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1., 12., log=True),
                      random_strength=trial.suggest_float("random_strength", 0., 2.))
        tree = CatBoostRegressor(**COMMON, **params, iterations=85, loss_function="MAE")
        tree.fit(x, y)
        return np.mean(np.abs(v - tree.predict(u, thread_count=3)))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    study.trials_dataframe(attrs=("number", "value", "params", "state")).to_csv(PILOT, index=False)
    print("Pilot MAE:", study.best_value, study.best_params, flush=True)
    return study.best_params


def train_base(train, params):
    x, y = train
    model = CatBoostRegressor(**COMMON, **params, iterations=350,
                              loss_function="MultiQuantile:alpha=" + LEVELS)
    model.fit(x, y - x.ramp.to_numpy())
    event = CatBoostClassifier(**COMMON, **params, iterations=200, loss_function="Logloss")
    event.fit(x, y >= THRESHOLD)
    return {"model": model, "event": event}


def finalize(base, meta, parts):
    bundle = calibrate(base, *parts[2:])
    key = stage(bundle, {**meta, "seed": SEED, "train_until": "2025-01-01",
                         "calibration_until": "2026-01-01", "quantiles": LEVELS,
                         "threshold": THRESHOLD, "pilot_sha256": digest(PILOT.read_bytes())})
    print("Staged shadow:", key, flush=True)
    return key


def run(trials):
    t = perf_counter()
    parts = slices()
    sizes = [len(y) for x, y in parts]
    print("Eligible rows:", sizes, flush=True)
    params = search(*parts[:2], trials)
    base = train_base(parts[0], params)
    meta = dict(params=params, pilot_trials=trials, samples=sizes, fit_seconds=perf_counter()-t)
    print(meta, flush=True)
    return finalize(base, meta, parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=60)
    with threadpool_limits(1):
        run(parser.parse_args().trials)
