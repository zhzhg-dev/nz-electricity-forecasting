"""Optional replay of lag-conditioned multi-lead neural challengers on CPU."""
from __future__ import annotations

import copy
import hashlib
import json
import platform
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
import torch

from src.config import PATHS
from src.models.demand_v2 import SLOT
from src.models.forward import SOURCES, block_bounds, history
from src.models.neural_challenger import FIT_END
from src.models.v4_deep_data import (
    DELAYS, LEADS, LOOKBACK, TUNE_END, calendar, cohort, inputs, splits,
)
from src.models.v4_deep_networks import NHiTS, PatchTST

MODELS = {"nhits": NHiTS, "patchtst": PatchTST}
SEEDS = (42, 314, 2718)
TUNE_SEED = 20261215
THREADS = 3
BATCH = 512
EPOCHS = 8
TRIALS = 4
SEARCH_EPOCHS = 3
SCALE = 100.


@dataclass
class Data:
    past: torch.Tensor
    known: torch.Tensor
    anchor: np.ndarray
    seasonal: np.ndarray
    response: torch.Tensor | None

    @property
    def origins(self):
        return len(self.past) // len(DELAYS)


def prepare(raw, clock, issues, *, labelled):
    index = np.tile(issues, len(DELAYS))
    x = inputs(raw, clock, index, np.repeat(DELAYS, len(issues)))
    response = None
    if labelled:
        y = (raw[index[:, None] + LEADS] - x.anchor) / SCALE
        if not np.isfinite(y).all():
            raise ValueError("Unobserved or invalid target")
        response = torch.tensor(y, dtype=torch.float32)
    return Data(torch.from_numpy(x.past), torch.from_numpy(x.known),
                x.anchor, x.seasonal, response)


@torch.inference_mode()
def predict(net, data):
    net.eval()
    return torch.cat([net(x, k) for x, k in zip(data.past.split(BATCH), data.known.split(BATCH))])


def fit(name, params, train, valid, seed, epochs):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    config = dict(params)
    rate = config.pop("lr")
    net = MODELS[name](train.known.shape[-1], **config)
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate)
    start = perf_counter()
    losses, scores = [], []
    best = float("inf")
    for epoch in range(epochs):
        net.train()
        total = 0.
        # One uniformly sampled latency per train origin per epoch, never new labels.
        n = train.origins
        order = torch.randperm(n, generator=gen)
        rows = order + n * torch.randint(len(DELAYS), (n,), generator=gen)
        for i in rows.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            out = net(train.past[i], train.known[i])
            loss = torch.nn.functional.l1_loss(out, train.response[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(i)
        losses.append(round(SCALE * total / n, 6))
        score = SCALE * (predict(net, valid) - valid.response).abs().mean().item()
        scores.append(round(score, 6))
        if score < best:
            state = copy.deepcopy(net.state_dict())
            best, selected = score, epoch + 1
        if epochs == EPOCHS:
            print(f"{name} seed={seed} epoch={epoch + 1} validation MAE={score:.3f}", flush=True)
    net.load_state_dict(state)
    return net, {
        "seed": seed, "parameters": sum(p.numel() for p in net.parameters()),
        "train_mae": losses, "validation_mae": scores, "best_epoch": selected,
        "seconds": round(perf_counter() - start, 3),
    }


def tune(name, train, valid):
    def objective(trial):
        config = {
            "lr": trial.suggest_float("lr", 0.001, 0.005, log=True),
            "dropout": trial.suggest_categorical("dropout", [0., 0.1]),
        }
        if name == "nhits":
            config["width"] = trial.suggest_categorical("width", [64, 96])
            config["pool"] = trial.suggest_categorical("pool", [12, 24])
        else:
            config["width"] = trial.suggest_categorical("width", [16, 24])
            config["patch"] = trial.suggest_categorical("patch", [24, 48])
        _, info = fit(name, config, train, valid, TUNE_SEED, SEARCH_EPOCHS)
        trial.set_user_attr("fit", info)
        return min(info["validation_mae"])

    study = optuna.create_study(
        study_name=name, direction="minimize", sampler=optuna.samplers.RandomSampler(seed=TUNE_SEED)
    )
    study.optimize(objective, n_trials=TRIALS)
    return study.best_params, [
        {"params": trial.params, **trial.user_attrs["fit"]} for trial in study.trials
    ]


def summarize(rows):
    summary = []
    for (split, hours, missing), part in rows.groupby(
        ["split", "horizon_hours", "missing_slots"], sort=False
    ):
        record = {"split": split, "horizon_hours": hours, "missing_slots": missing, "n": len(part)}
        errors = {}
        for name in ("v3", "lag_ramp", *MODELS):
            err = (part[name + "_mw"] - part.actual_mw).abs()
            errors[name] = err
            record[name + "_mae"] = err.mean()
        for name in MODELS:
            delta = errors[name] - errors["v3"]
            lo, hi = block_bounds(part.target_start_utc, delta)
            record.update({name + "_delta": delta.mean(), name + "_lo": lo, name + "_hi": hi})
        summary.append(record)
    return pd.DataFrame(summary)


def run():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    snapshots = PATHS.root / "data/snapshots"
    series = history(snapshots)
    raw = series.to_numpy()
    clock = calendar(pd.date_range(series.index[0], periods=len(raw) + max(LEADS), freq=SLOT))
    train, valid = splits(series)
    rng = np.random.default_rng(TUNE_SEED)
    small_train = np.sort(rng.choice(train, len(train) // 4, replace=False))
    small_valid = np.sort(rng.choice(valid, len(valid) // 4, replace=False))
    search = [prepare(raw, clock, i, labelled=True) for i in (small_train, small_valid)]
    full = [prepare(raw, clock, i, labelled=True) for i in (train, valid)]
    meta = {
        "device": "cpu", "threads": THREADS, "torch": torch.__version__,
        "python": platform.python_version(), "platform": platform.system(),
        "numpy": np.__version__, "pandas": pd.__version__, "optuna": optuna.__version__,
        "lookback": LOOKBACK, "delays": DELAYS, "batch": BATCH, "epochs": EPOCHS,
        "fit_end_utc": FIT_END.isoformat(), "validation_end_utc": TUNE_END.isoformat(),
        "training_origins": len(train), "validation_origins": len(valid),
        "search_training_origins": len(small_train), "search_validation_origins": len(small_valid),
        "trial_seed": TUNE_SEED, "trial_epochs": SEARCH_EPOCHS, "trials": TRIALS,
    }
    ensembles = {}
    for name in MODELS:
        params, trials = tune(name, *search)
        meta[name] = {"trials": trials, "params": params, "members": []}
        ensembles[name] = []
        for seed in SEEDS:
            net, info = fit(name, params, *full, seed, EPOCHS)
            ensembles[name].append(net)
            meta[name]["members"].append(info)

    # No released evaluation outcomes are used for architecture, epoch or seed selection.
    release = PATHS.processed / "forward_predictions.csv.gz"
    dates = ["issue_utc", "target_start_utc", "target_end_utc"]
    rows = pd.read_csv(release, parse_dates=dates, usecols=[
        *dates, "split", "horizon_hours", "actual_mw", "blend_mw",
    ])
    issues, base = cohort(series, rows)
    test = prepare(raw, clock, issues, labelled=False)
    rows = pd.concat([
        base.assign(missing_slots=d, row=base.row + i * len(issues))
        for i, d in enumerate(DELAYS)
    ], ignore_index=True)
    loc = rows.row.to_numpy(), rows.lead.to_numpy()
    rows["v3_mw"] = np.where(rows.missing_slots == 0, rows.blend_mw, test.seasonal[loc])
    rows["lag_ramp_mw"] = test.anchor[loc].round(6)
    meta.update({"test_origins": len(issues), "scored_rows": len(rows)})
    for name, models in ensembles.items():
        estimates = []
        for net, info in zip(models, meta[name]["members"]):
            start = perf_counter()
            estimate = test.anchor[loc] + SCALE * predict(net, test).numpy()[loc]
            info["inference_seconds"] = round(perf_counter() - start, 3)
            info["test_mae"] = round(float(np.abs(estimate - rows.actual_mw).mean()), 6)
            estimates.append(estimate)
        rows[name + "_mw"] = np.mean(estimates, axis=0).round(6)

    columns = ["v3_mw", "lag_ramp_mw", "nhits_mw", "patchtst_mw"]
    if not np.isfinite(rows[columns]).all(axis=None):
        raise ValueError("Non-finite predictions")
    summary = summarize(rows)
    out = PATHS.reports
    summary.to_csv(out / "v4_deep.csv", index=False, float_format="%.8f")
    ledger = out / "v4_deep_predictions.csv.gz"
    rows[["issue_utc", "horizon_hours", "missing_slots", *columns]].to_csv(
        ledger, index=False, float_format="%.6f",
        lineterminator="\n", compression={"method": "gzip", "mtime": 0},
    )
    files = [release, ledger, *[snapshots / f"{source}.csv.gz" for source in SOURCES]]
    meta["sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (out / "v4_deep.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run()
