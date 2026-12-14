"""Full-year UNI replay using archived ECMWF forecasts (see docs/annual_weather.md)."""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from urllib3.util.retry import Retry

from src.config import PATHS
from src.models.demand_v2 import SLOT, ZONE, boundary, features
from src.models.forward import history
from src.models.weather_study import API, MODEL, SITES, match_vintages, parse_run

FIRST = boundary("2025-12-01")
STOP = boundary("2026-12-01")
RUNS = pd.date_range(pd.Timestamp("2025-10-01", tz="UTC"), STOP.floor("D"), freq="D")
SNAPSHOTS = PATHS.root / "data/snapshots"
ARCHIVE = SNAPSHOTS / "weather_year.csv.gz"
MANIFEST = SNAPSHOTS / "weather_year.manifest.json"
CACHE = PATHS.root / "data/raw/weather_year"
LAGS = (8, 12)
VARIANTS = {"no_weather": [], "auckland": ["Auckland"], "auckland_whangarei": list(SITES)}
SEASONS = ("summer", "autumn", "winter", "spring")


def run_url(init: pd.Timestamp) -> str:
    params = {
        "models": MODEL, "run": init.strftime("%Y-%m-%dT%H:%M"),
        "latitude": ",".join(str(p[0]) for p in SITES.values()),
        "longitude": ",".join(str(p[1]) for p in SITES.values()),
        "hourly": "temperature_2m", "timezone": "GMT", "forecast_days": 4,
    }
    return requests.Request("GET", API, params=params).prepare().url


def read_run(client: requests.Session, init: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    url = run_url(init)
    cached = CACHE / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    if cached.exists():
        entry = json.loads(cached.read_text(encoding="utf-8"))
    else:
        response = client.get(url, timeout=35)
        response.raise_for_status()
        entry = {"url": url, "retrieved_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                 "body": response.content.decode("utf-8"),
                 "response_body_sha256": hashlib.sha256(response.content).hexdigest()}
        sleep(0.75)
    raw = entry.pop("body")
    if entry["url"] != url or hashlib.sha256(raw.encode()).hexdigest() != entry["response_body_sha256"]:
        raise ValueError(f"Corrupt weather cache for {init}")
    points = json.loads(raw)
    frame = parse_run(points, init, lag_hours=8)[["init_utc", "valid_utc", "site", "temperature_c"]]
    if len(frame) != 96 * len(SITES) or np.isinf(frame.temperature_c).any() or frame.temperature_c.isna().all():
        raise ValueError(f"Invalid four-day forecast for {init}")
    if not cached.exists():
        cached.write_text(json.dumps({**entry, "body": raw}), encoding="utf-8")
    entry.update(init_utc=init.isoformat(), grids=[[p["latitude"], p["longitude"]] for p in points],
                 rows=len(frame), missing=int(frame.temperature_c.isna().sum()))
    return frame, entry


def fetch_batch(inits: pd.DatetimeIndex) -> list:
    with requests.Session() as client:
        retry = Retry(total=2, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
        client.mount("https://", HTTPAdapter(max_retries=retry))
        return [read_run(client, init) for init in inits]


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    # Each of three workers reuses one connection. Validated raw responses survive interruptions.
    with ThreadPoolExecutor(max_workers=3) as pool:
        batches = pool.map(fetch_batch, [RUNS[i::3] for i in range(3)])
        results = sorted((pair for batch in batches for pair in batch), key=lambda pair: pair[1]["init_utc"])
    frames, requests_log = zip(*results, strict=True)
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(ARCHIVE, index=False, lineterminator="\n", compression={"method": "gzip", "mtime": 0})
    MANIFEST.write_text(json.dumps({
        "provider": "ECMWF via Open-Meteo", "model": MODEL, "requested_sites": SITES,
        "docs": "https://open-meteo.com/en/docs/single-runs-api",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "changes": "Extracted hourly forecast temperatures in Celsius; normalized two sites to long-format UTC.",
        "sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(), "requests": requests_log,
    }, indent=2) + "\n", encoding="utf-8")


def load_archive(path: Path = ARCHIVE, manifest: Path = MANIFEST) -> pd.DataFrame:
    receipt = json.loads(manifest.read_text(encoding="utf-8"))
    if (receipt["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
            or receipt["model"] != MODEL
            or [r["url"] for r in receipt["requests"]] != [run_url(init) for init in RUNS]):
        raise ValueError("Weather snapshot checksum, model or requested run mismatch")
    data = pd.read_csv(path, parse_dates=["init_utc", "valid_utc"])
    expected = pd.MultiIndex.from_product([RUNS, SITES, pd.timedelta_range("0h", periods=96, freq="h")])
    observed = pd.MultiIndex.from_arrays([data.init_utc, data.site, data.valid_utc - data.init_utc])
    if not expected.equals(observed):
        raise ValueError("Incomplete two-site hourly weather grid")
    missing = data.temperature_c.isna().groupby(data.init_utc).sum()
    if missing.tolist() != [r["missing"] for r in receipt["requests"]]:
        raise ValueError("Weather missingness disagrees with the manifest")
    return data


def paired_weather(archive: pd.DataFrame, issues: pd.DatetimeIndex, steps: int):
    """All models and both arrival scenarios use the same complete-case cohort."""
    matches = {}
    for hours in LAGS:
        timed = archive.assign(available_utc=archive.init_utc + pd.Timedelta(hours=hours))
        matches[hours] = match_vintages(timed, issues, steps)
    paired = np.logical_and.reduce([frame.init_utc.notna() for frame in matches.values()])
    return matches, paired


def folds(issues: pd.DatetimeIndex, steps: int, usable: pd.Series):
    # Split on NZ *target* month. Even the first issue in a month must follow the last fit label.
    months = pd.date_range(FIRST.tz_convert(ZONE), STOP.tz_convert(ZONE), freq="MS").tz_convert("UTC")
    targets = issues + steps * SLOT
    for start, stop in zip(months[:-1], months[1:], strict=True):
        fit_at = start - steps * SLOT
        train = usable & (targets + SLOT <= fit_at)
        test = (start <= targets) & (targets < stop)
        if train.sum() < 200 or (test & usable).sum() < 50:
            raise ValueError(f"Insufficient paired history for month beginning {start}")
        yield fit_at, train, test


def forecast(x: pd.DataFrame, truth: pd.Series, train, test):
    model = HistGradientBoostingRegressor(
        max_iter=125, max_leaf_nodes=31, learning_rate=0.08, l2_regularization=0.2,
        early_stopping=False, random_state=42,
    )
    model.fit(x.loc[train], truth.loc[train])
    return model.predict(x.loc[test])


def replay(demand: pd.Series, archive: pd.DataFrame, steps: int) -> pd.DataFrame:
    x, truth, _ = features(demand, steps)
    matches, paired = paired_weather(archive, x.index, steps)
    can_issue = x.baseline_mw.notna() & paired
    usable = truth.notna() & can_issue
    frames = []
    for fit_at, train, slots in folds(x.index, steps, usable):
        # Whether a future demand measurement exists is not known at issue.
        test = slots & can_issue
        no_weather = forecast(x, truth, train, test)
        for lag, weather in matches.items():
            frame = pd.DataFrame({
                "lag_hours": lag, "horizon_hours": steps // 2, "fit_utc": fit_at, "train_n": int(train.sum()),
                "issue_utc": x.index[slots], "target_utc": x.index[slots] + steps * SLOT,
                "init_utc": weather.init_utc[slots], "actual_mw": truth[slots],
                "baseline_mw": x.baseline_mw[slots], "paired_weather": paired[slots],
            }, index=x.index[slots])
            for name, sites in VARIANTS.items():
                values = forecast(x.join(weather[sites]), truth, train, test) if sites else no_weather
                frame.loc[x.index[test], name + "_mw"] = values
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def week_interval(part: pd.DataFrame, difference: pd.Series) -> tuple[float, float]:
    """Paired circular 7-day blocks; retain gaps and 46/50-slot NZ dates in the weights."""
    days = pd.date_range(FIRST.tz_convert(ZONE), STOP.tz_convert(ZONE), freq="D", inclusive="left")
    daily = difference.groupby(part.target_utc.dt.tz_convert(ZONE).dt.normalize()).agg(["sum", "count"])
    daily = daily.reindex(days, fill_value=0)
    starts = np.random.default_rng(42).integers(0, len(days), size=(2000, (len(days) + 6) // 7))
    sample = (starts[..., None] + np.arange(7)).reshape(len(starts), -1)[:, :len(days)] % len(days)
    changes = daily["sum"].to_numpy()[sample].sum(axis=1) / daily["count"].to_numpy()[sample].sum(axis=1)
    return tuple(np.quantile(changes, [0.025, 0.975]))


def score(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (lag, horizon), data in frame.groupby(["lag_hours", "horizon_hours"]):
        local = data.target_utc.dt.tz_convert(ZONE)
        periods = [("year", data)]
        periods.extend((season, data[(local.dt.month % 12) // 3 == i]) for i, season in enumerate(SEASONS))
        periods.extend(data.groupby(local.dt.strftime("%Y-%m")))
        for period, slots in periods:
            eligible = slots.actual_mw.notna() & slots.baseline_mw.notna()
            part = slots[eligible & slots.paired_weather]
            reference = (part.no_weather_mw - part.actual_mw).abs()
            for name in VARIANTS:
                error = (part[name + "_mw"] - part.actual_mw).abs()
                if part.empty or not np.isfinite(error).all():
                    raise ValueError(f"Missing paired predictions for {period} / {name}")
                difference = error - reference
                low, high = week_interval(part, difference) if period == "year" else (np.nan, np.nan)
                extra = extra_low = extra_high = np.nan
                if name == "auckland_whangarei":
                    increment = error - (part.auckland_mw - part.actual_mw).abs()
                    extra = increment.mean()
                    if period == "year":
                        extra_low, extra_high = week_interval(part, increment)
                rows.append({
                    "lag_hours": lag, "horizon_hours": horizon, "period": period, "weather": name,
                    "slots": len(slots), "eligible_n": int(eligible.sum()), "test_n": len(part),
                    "test_runs": part.init_utc.nunique(), "mae_mw": error.mean(),
                    "baseline_mae_mw": (part.baseline_mw - part.actual_mw).abs().mean(),
                    "delta_vs_no_weather_mw": difference.mean(),
                    "year_delta_p025_mw": low, "year_delta_p975_mw": high,
                    "delta_vs_auckland_mw": extra,
                    "year_extra_site_p025_mw": extra_low, "year_extra_site_p975_mw": extra_high,
                })
    return pd.DataFrame(rows)


def evaluate():
    archive = load_archive()
    demand = history(SNAPSHOTS)
    with threadpool_limits(limits=2):
        frame = pd.concat([replay(demand, archive, steps) for steps in (12, 48)], ignore_index=True)
    metrics = score(frame)
    frame.to_csv(PATHS.reports / "annual_weather_predictions.csv.gz", index=False,
                 lineterminator="\n", float_format="%.9f", compression={"method": "gzip", "mtime": 0})
    metrics.to_csv(PATHS.reports / "annual_weather.csv", index=False, lineterminator="\n")
    print(metrics[metrics.period == "year"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fetch", "evaluate"])
    args = parser.parse_args()
    if args.command == "fetch":
        fetch()
    else:
        evaluate()
