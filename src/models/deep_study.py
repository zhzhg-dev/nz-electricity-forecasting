"""Optional frozen CPU challengers. Run with python -m src.models.deep_study."""
from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.deep_networks import LOOKBACK, PatchTST, TemporalFusionTransformer
from src.models.demand_v2 import HORIZON_STEPS, SLOT, boundary
from src.models.forward import DATES, block_bounds, history
from src.models.neural_challenger import FIT_END, examples, training_mask

import torch

SEED = 20261215
EPOCHS = 6
BATCH = 256
THREADS = 4
RATE = 0.002
MODELS = {"patchtst": PatchTST, "tft": TemporalFusionTransformer}


@dataclass
class Windows:
    issue: pd.DatetimeIndex
    past: torch.Tensor
    known: torch.Tensor
    anchors: np.ndarray
    train: np.ndarray
    response: torch.Tensor
    center: np.ndarray
    scale: np.ndarray


def prepare(demand: pd.Series) -> Windows:
    x, anchors, targets = examples(demand)
    # Row t in 'lag' ends *at* issue t, including across DST changes.
    lag = demand.ffill().shift(1)
    channels = pd.concat([lag, lag.diff(48), lag.diff(336)], axis=1)
    # A complete 48-tick input plus one week of history for the oldest change.
    past = np.lib.stride_tricks.sliding_window_view(channels.to_numpy(), LOOKBACK, axis=0)
    valid = np.isfinite(past).all(axis=(1, 2))
    issue = demand.index[LOOKBACK - 1:][valid]
    past = past[valid].transpose(0, 2, 1)
    train = np.flatnonzero((training_mask(targets) & anchors.notna().all(axis=1)).loc[issue])
    if len(train) < BATCH:
        raise ValueError("Too few completed training windows")

    # Missing historical ramp covariates use a neutral zero change, never a future value.
    known = np.stack([
        np.column_stack([
            x[f"sin_hour_{h}"], x[f"cos_hour_{h}"], x[f"weekend_{h}"], x[f"holiday_{h}"],
            np.full(len(x), h / max(HORIZON_STEPS)), x[f"ramp_{h}"].fillna(0),
            x[f"past_day_ramp_{h}"].fillna(0), x[f"past_week_ramp_{h}"].fillna(0),
        ]) for h in HORIZON_STEPS
    ], axis=1)[demand.index.get_indexer(issue)]
    base = anchors.loc[issue].to_numpy()
    residual = targets.loc[issue[train]].to_numpy() - base[train]
    if not np.isfinite(base).all() or not np.isfinite(residual).all():
        raise ValueError("Missing anchor or training target")

    def normalize(array, fit):
        values = (array - fit.mean(axis=0)) / fit.std(axis=0).clip(min=1e-6)
        return torch.tensor(values, dtype=torch.float32)

    return Windows(
        issue, normalize(past, np.vstack(past[train])), normalize(known, np.vstack(known[train])),
        base, train, normalize(residual, residual), residual.mean(axis=0),
        residual.std(axis=0).clip(min=1e-6),
    )


def fit_predict(data: Windows, model_type, test: np.ndarray):
    torch.manual_seed(SEED)
    order = torch.Generator().manual_seed(SEED)
    model = model_type()
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE)
    train = torch.from_numpy(data.train)
    losses = []
    start = perf_counter()
    for epoch in range(EPOCHS):
        total = 0.
        for batch in torch.randperm(len(train), generator=order).split(BATCH):
            rows = train[batch]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(data.past[rows], data.known[rows])
            loss = torch.nn.functional.l1_loss(prediction, data.response[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(round(total / len(train), 6))
        print(f"{model_type.__name__} {epoch+1}/{EPOCHS}: train scaled MAE {losses[-1]}", flush=True)
    fitted = perf_counter()
    model.eval()
    with torch.inference_mode():
        out = torch.cat([model(data.past[i], data.known[i])
                         for i in torch.from_numpy(test).split(BATCH)]).numpy()
    elapsed = perf_counter() - fitted
    estimate = data.anchors[test] + data.center + data.scale * out
    if not np.isfinite(estimate).all():
        raise ValueError("Non-finite predictions")
    return estimate, {
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_scaled_mae": losses,
        "train_seconds": round(fitted - start, 3),
        "inference_seconds": round(elapsed, 3),
    }


def cohort(demand, data, rows):
    """Map each released timestamp/lead to one prediction; fail on omissions or duplicates."""
    parts = []
    for step in HORIZON_STEPS:
        for split, (first, stop) in DATES.items():
            f = rows.loc[(rows.split == split) & (rows.horizon_hours == step / 2)].copy()
            f = f.sort_values("issue_utc")
            issues = pd.date_range(boundary(first), boundary(stop) - (step + 1) * SLOT, freq=SLOT)
            start = issues + step * SLOT
            i = data.issue.get_indexer(issues)
            j = HORIZON_STEPS.index(step)
            if (not issues.equals(pd.DatetimeIndex(f.issue_utc)) or (i < 0).any()
                    or not start.equals(pd.DatetimeIndex(f.target_start_utc))
                    or not (start + SLOT).equals(pd.DatetimeIndex(f.target_end_utc))
                    or not np.allclose(demand.loc[start], f.actual_mw, rtol=0, atol=1e-6)
                    or not np.allclose(data.anchors[i, j], f.baseline_mw, rtol=0, atol=1e-6)
                    or not np.isfinite(f.blend_mw).all()):
                raise ValueError(f"Released cohort mismatch: {split}, {step} half-hours")
            parts.append(f.assign(row=i, lead=j))
    paired = pd.concat(parts, ignore_index=True)
    if len(paired) != len(rows):
        raise ValueError("Unexpected released rows")
    return paired


def summarize(rows):
    summary = []
    for (split, hours), part in rows.groupby(["split", "horizon_hours"], sort=False):
        record = {"split": split, "horizon_hours": hours, "n": len(part)}
        errors = {}
        for name in ("baseline", "blend", *MODELS):
            errors[name] = (part[name + "_mw"] - part.actual_mw).abs()
            record[name + "_mae"] = errors[name].mean()
        for name in MODELS:
            delta = errors[name] - errors["blend"]
            lo, hi = block_bounds(part.target_start_utc, delta)
            record.update({name + "_delta": delta.mean(), name + "_lo": lo, name + "_hi": hi})
        summary.append(record)
    return pd.DataFrame(summary)


def run():
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    demand = history(PATHS.root / "data/snapshots")
    data = prepare(demand)
    dates = ["issue_utc", "target_start_utc", "target_end_utc"]
    released = pd.read_csv(
        PATHS.processed / "forward_predictions.csv.gz", parse_dates=dates,
        usecols=[*dates, "split", "horizon_hours", "actual_mw", "baseline_mw", "blend_mw"],
    )
    rows = cohort(demand, data, released)
    test, lookup = np.unique(rows.row, return_inverse=True)
    meta = {
        "device": "cpu", "threads": THREADS, "seed": SEED, "epochs": EPOCHS,
        "batch": BATCH, "learning_rate": RATE, "lookback": LOOKBACK,
        "torch": torch.__version__, "python": platform.python_version(),
        "pandas": pd.__version__, "numpy": np.__version__, "os": platform.system(),
        "fit_end_utc": FIT_END.isoformat(), "training_origins": len(data.train),
        "test_origins": len(test), "scored_rows": len(rows),
    }
    for name, model_type in MODELS.items():
        values, meta[name] = fit_predict(data, model_type, test)
        rows[name + "_mw"] = values[lookup, rows.lead.to_numpy()].round(6)
    summary = summarize(rows)
    out = PATHS.reports
    summary.to_csv(out / "deep_study.csv", index=False, float_format="%.8f")
    rows[["issue_utc", "horizon_hours", "patchtst_mw", "tft_mw"]].to_csv(
        out / "deep_study_predictions.csv.gz", index=False, float_format="%.6f",
        lineterminator="\n", compression={"method": "gzip", "mtime": 0},
    )
    (out / "deep_study_run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run()
