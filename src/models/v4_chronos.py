"""Offline, zero-shot Chronos-2 replay. No model training or changes to serving."""
from __future__ import annotations

import json
import platform
from importlib.metadata import version
from time import perf_counter

import holidays
import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.annual_weather import ARCHIVE, SNAPSHOTS, load_archive
from src.models.demand_v2 import HORIZON_STEPS, SLOT, ZONE
from src.models.forward import SOURCES, history
from src.models.v4_chronos_weights import FILES, MODEL, REVISION, sha256, weights

REFERENCE = PATHS.root / "data/processed/forward_predictions.csv.gz"
PREDICTIONS = PATHS.reports / "v4_chronos_predictions.csv.gz"
METADATA = PATHS.reports / "v4_chronos_run.json"
DELAYS = (0, 1, 5, 7)
EXPERIMENTS = (
    *(("demand", 28, delay) for delay in DELAYS),
    *(("demand", days, 0) for days in (7, 56)),
    *((name, 14, delay) for name in ("demand", "calendar", "calendar_weather") for delay in DELAYS),
)
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
OUTPUTS = ["lower_mw", "p10", "p25", "chronos_mw", "p75", "p90", "upper_mw"]
THREADS = 6
BATCH_SIZE = 32
WEATHER_LAG = pd.Timedelta(hours=8)
NZ_HOLIDAYS = holidays.country_holidays("NZ", years=[2025, 2026])


def cohort() -> pd.DatetimeIndex:
    """Freeze local dates and clocks independently of observed and predicted load."""
    return pd.DatetimeIndex([
        pd.Timestamp(year=2026, month=month, day=day, hour=hour, tz=ZONE)
        for month in range(1, 12)
        for day in (5, 12, 19, 26)
        for hour in (3, 9, 15, 21)
    ]).tz_convert("UTC")


def reference(demand: pd.Series) -> pd.DataFrame:
    """Use exactly the same target slots as the served-policy replay."""
    frame = pd.read_csv(REFERENCE, parse_dates=["issue_utc", "target_start_utc"])
    keys = pd.MultiIndex.from_product(
        [cohort(), np.array(HORIZON_STEPS) / 2], names=["issue_utc", "horizon_hours"]
    )
    frame = frame.set_index(keys.names, verify_integrity=True).loc[keys].reset_index()
    targets = pd.DatetimeIndex(frame.target_start_utc)
    if not targets.equals(pd.DatetimeIndex(frame.issue_utc + 2 * frame.horizon_hours * SLOT)):
        raise ValueError("Target offset mismatch")
    np.testing.assert_allclose(frame.actual_mw, demand.loc[targets], atol=1e-6, rtol=0)
    frame["seasonal_mw"] = np.median(
        [demand.loc[targets - pd.Timedelta(weeks=w)].to_numpy() for w in (1, 2, 3, 4)],
        axis=0,
    )
    if not np.isfinite(frame[["actual_mw", "seasonal_mw", "blend_mw"]]).all().all():
        raise ValueError("Incomplete policy or truth")
    return frame


def temperature(weather: pd.Series, index: pd.DatetimeIndex, issue: pd.Timestamp) -> np.ndarray:
    """Issue-safe daily 00 UTC ECMWF runs, held constant within each valid hour."""
    available_by = index.where(index < issue, issue)
    inits = (available_by - WEATHER_LAG).floor("D")
    keys = pd.MultiIndex.from_arrays([inits, index.floor("h")])
    values = weather.reindex(keys).to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Incomplete archived forecast: refusing to change the sample")
    return values


def request(demand, issue, days, delay, variant, weather=None):
    """Predict through the masked tail; no labels, forecasts or imputation in history."""
    if (variant, days, delay) not in EXPERIMENTS:
        raise ValueError("Unsupported experiment")
    start = issue - days * 48 * SLOT
    first_unobserved = issue - delay * SLOT
    index = pd.date_range(start, issue + max(HORIZON_STEPS) * SLOT, freq=SLOT)
    n = index.get_loc(first_unobserved)
    task = {"target": demand.loc[index[:n]].to_numpy(dtype=np.float32)}
    if variant != "demand":
        local = index.tz_convert(ZONE)
        off = [(d.weekday() >= 5 or d in NZ_HOLIDAYS) for d in local.date]
        values = {
            "off_day": np.asarray(off, dtype=np.float32),
            "clock": (local.hour + local.minute / 60).to_numpy(dtype=np.float32),
        }
        if variant == "calendar_weather":
            values["auckland_c"] = temperature(weather, index, issue)
        task["past_covariates"] = {k: v[:n] for k, v in values.items()}
        task["future_covariates"] = {k: v[n:] for k, v in values.items()}
    return task


def forecast(pipeline, tasks, delay):
    length = max(HORIZON_STEPS) + delay + 1
    outputs, _ = pipeline.predict_quantiles(
        inputs=tasks, prediction_length=length, batch_size=BATCH_SIZE,
        quantile_levels=QUANTILES, cross_learning=False,
    )
    # Index 0 forecasts issue - delay*30min, not the first scored target.
    positions = delay + np.asarray(HORIZON_STEPS)
    result = np.stack([q[0, positions].numpy() for q in outputs]).reshape(-1, len(QUANTILES))
    if not np.isfinite(result).all():
        raise ValueError("Invalid quantiles")
    crossings = int((np.diff(result, axis=1) < 0).any(axis=1).sum())
    # Preserve the native median. Repair each wing separately if quantiles cross.
    result[:, :3] = np.minimum(np.sort(result[:, :3]), result[:, 3:4])
    result[:, 4:] = np.maximum(np.sort(result[:, 4:]), result[:, 3:4])
    return result, crossings


def time_one(pipeline, task):
    milliseconds = []
    for _ in range(11):
        started = perf_counter()
        result, _ = forecast(pipeline, [task], 0)
        milliseconds.append(round(1000 * (perf_counter() - started), 3))
    return result, {"first_ms": milliseconds[0], "warm_ms": milliseconds[1:]}


def run():
    import torch
    from chronos import Chronos2Pipeline

    torch.set_num_threads(THREADS)
    torch.manual_seed(42)
    demand = history(SNAPSHOTS)
    frame = reference(demand)
    weather = load_archive().query("site == 'Auckland'").set_index(["init_utc", "valid_utc"]).temperature_c
    started = perf_counter()
    pipeline = Chronos2Pipeline.from_pretrained(
        str(weights()), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, device_map="cpu",
    )
    load_seconds = perf_counter() - started
    single, one_timing = time_one(pipeline, request(demand, cohort()[0], 28, 0, "demand"))
    rows, timings = [], []
    for variant, days, delay in EXPERIMENTS:
        tasks = [request(demand, issue, days, delay, variant, weather) for issue in cohort()]
        started = perf_counter()
        result, crossings = forecast(pipeline, tasks, delay)
        elapsed = perf_counter() - started
        if not rows:
            np.testing.assert_allclose(result[:len(HORIZON_STEPS)], single, atol=0.02, rtol=0)
        meta = dict(variant=variant, context_days=days, delay_slots=delay)
        timings.append(dict(**meta, inference_seconds=round(elapsed, 3), crossings=crossings))
        print(timings[-1], flush=True)
        part = frame[["issue_utc", "target_start_utc", "horizon_hours", "actual_mw"]].assign(
            **meta, policy_mw=frame.seasonal_mw if delay else frame.blend_mw,
        )
        part[OUTPUTS] = result.astype(float)
        rows.append(part)

    PATHS.reports.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(PREDICTIONS, index=False, compression={"method": "gzip", "mtime": 0},
                           lineterminator="\n")
    paths = [REFERENCE, ARCHIVE, *(SNAPSHOTS / f"{name}.csv.gz" for name in SOURCES), PREDICTIONS]
    manifest = {
        "model": MODEL, "revision": REVISION, "weights_sha256": FILES,
        "python": platform.python_version(), "device": "cpu", "threads": THREADS,
        "single_request": one_timing, "quantiles": dict(zip(OUTPUTS, QUANTILES)),
        "batch_size": BATCH_SIZE, "load_seconds": round(load_seconds, 3), "timings": timings,
        "versions": {p: version(p) for p in ("torch", "chronos-forecasting", "transformers",
                                             "numpy", "pandas", "holidays")},
        "sha256": {p.name: sha256(p) for p in paths},
    }
    METADATA.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
