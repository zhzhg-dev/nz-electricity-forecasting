"""Matched-vintage UNI weather ablation; see docs/weather_study.md."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from urllib3.util.retry import Retry

from src.config import PATHS
from src.models.demand_v2 import SLOT, boundary, features, load_demand


API = "https://single-runs-api.open-meteo.com/v1/forecast"
SITES = {"Auckland": (-36.85, 174.76), "Whangarei": (-35.73, 174.32)}
DATE_COLS = ["init_utc", "available_utc", "valid_utc"]
MODEL = "ecmwf_ifs"


def parse_run(payload: list, init: pd.Timestamp, lag_hours: int) -> pd.DataFrame:
    if not isinstance(payload, list) or len(payload) != len(SITES):
        raise ValueError("Expected responses for both requested locations")
    parts = []
    for (site, (lat, lon)), point in zip(SITES.items(), payload, strict=True):
        if abs(point["latitude"] - lat) > 0.5 or abs(point["longitude"] - lon) > 0.5:
            raise ValueError(f"Forecast location mismatch for {site}")
        if point.get("utc_offset_seconds") != 0 or point["hourly_units"]["temperature_2m"] != "°C":
            raise ValueError("Require UTC hourly times and Celsius")
        valid_times = pd.DatetimeIndex(pd.to_datetime(point["hourly"]["time"], utc=True))
        if not len(valid_times) or not valid_times.equals(pd.date_range(init, periods=len(valid_times), freq="h")):
            raise ValueError("Unexpected valid-time grid for requested 00 UTC initialization")
        rows = pd.DataFrame({
            "valid_utc": valid_times,
            "temperature_c": point["hourly"]["temperature_2m"],
            "init_utc": init, "site": site,
            "available_utc": init + pd.Timedelta(hours=lag_hours),
            "availability_basis": f"assumed_init_plus_{lag_hours}h",
        })
        parts.append(rows)
    return pd.concat(parts, ignore_index=True)


def fetch(start: str, end: str, output: Path, lag_hours: int = 8, provenance: Path | None = None):
    first, last = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    if (first < pd.Timestamp("2025-10-01", tz="UTC") or first > last or lag_hours <= 0
            or first != first.normalize() or last != last.normalize()):
        raise ValueError("Use dates from 2025-10-01 onward and a positive availability-lag scenario")
    vintages = []
    requests_log = []
    with requests.Session() as client:
        retry = Retry(total=2, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        client.mount("https://", HTTPAdapter(max_retries=retry))
        # Four-day stride samples different weekdays and limits the archive request budget.
        for init in pd.date_range(first, last, freq="4D"):
            params = {
                "models": MODEL, "run": init.strftime("%Y-%m-%dT%H:%M"),
                "latitude": ",".join(str(p[0]) for p in SITES.values()),
                "longitude": ",".join(str(p[1]) for p in SITES.values()),
                "hourly": "temperature_2m", "timezone": "GMT", "forecast_days": 4,
            }
            response = client.get(API, params=params, timeout=35)
            response.raise_for_status()
            vintage = parse_run(response.json(), init, lag_hours)
            vintage["source_url"] = response.url
            vintages.append(vintage)
            requests_log.append({
                "requested_run_utc": init.isoformat(), "url": response.url,
                "retrieved_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "response_body_sha256": hashlib.sha256(response.content).hexdigest(),
                "returned_grids": [[point["latitude"], point["longitude"]] for point in response.json()],
                "nonmissing_temperature_rows": int(vintage.temperature_c.notna().sum()),
            })
    table = pd.concat(vintages, ignore_index=True)
    table = table.dropna(subset=["temperature_c"])
    if table.empty:
        raise ValueError("Selected weather archive returned no temperature values")
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    if provenance is not None:
        provenance.parent.mkdir(parents=True, exist_ok=True)
        provenance.write_text(json.dumps({
            "provider": "Open-Meteo", "model": MODEL, "requested_sites": SITES,
            "endpoint": API, "provider_docs": "https://open-meteo.com/en/docs/single-runs-api",
            "initialization_identity": "Request parameter run, checked against first returned hour; model ID not echoed",
            "availability_basis": f"assumed_init_plus_{lag_hours}h",
            "normalized_archive_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "requests": requests_log,
        }, indent=2), encoding="utf-8")


def match_vintages(archive: pd.DataFrame, issue: pd.DatetimeIndex, steps: int) -> pd.DataFrame:
    """Use the newest complete run for both sites that was available at issue."""
    data = archive.copy()
    for col in DATE_COLS:
        data[col] = pd.to_datetime(data[col], utc=True, errors="raise")
    if data[DATE_COLS].isna().any().any() or (data.available_utc < data.init_utc).any():
        raise ValueError("Invalid weather run timestamps")
    if data.duplicated(["site", "valid_utc", "init_utc"]).any():
        raise ValueError("Duplicate weather vintage/site/valid hour")
    if not pd.DatetimeIndex(data.valid_utc).floor("h").equals(pd.DatetimeIndex(data.valid_utc)):
        raise ValueError("This study expects hourly forecast valid times")
    data = data[data.site.isin(SITES)]
    data["temperature_c"] = pd.to_numeric(data.temperature_c, errors="raise")
    if np.isinf(data.temperature_c).any():
        raise ValueError("Nonfinite forecast temperature")
    key = ["valid_utc", "init_utc"]
    wide = data.pivot(index=key, columns="site", values="temperature_c").reindex(columns=SITES)
    wide = wide.dropna().join(data.groupby(key)["available_utc"].max()).reset_index()
    requests_frame = pd.DataFrame({"issue_utc": issue, "valid_utc": (issue + steps * SLOT).floor("h")})
    joined = requests_frame.merge(wide, on="valid_utc")
    age = joined.issue_utc - joined.init_utc
    valid = joined[(joined.available_utc <= joined.issue_utc) & (age <= pd.Timedelta(hours=36))]
    latest = valid.sort_values("init_utc").drop_duplicates("issue_utc", keep="last")
    return latest.set_index("issue_utc").reindex(issue)


def evaluate(archive_path: Path, demand_path: Path, split: str, output: Path):
    archive = pd.read_csv(archive_path)
    y = load_demand(demand_path, None)
    split_at = boundary(split)
    rows = []
    with threadpool_limits(limits=2):
        for steps in (12, 48):
            x, truth, _ = features(y, steps)
            ready = x.index + (steps + 1) * SLOT
            w = match_vintages(archive, x.index, steps)
            matched = truth.notna() & x.baseline_mw.notna() & w.available_utc.notna()
            train = matched & (ready <= split_at)
            test = matched & (x.index >= split_at)
            if train.sum() < 200 or test.sum() < 50:
                raise ValueError(f"Insufficient matched {steps/2:g}h data: {train.sum()} train, {test.sum()} test")
            joined = x.join(w[list(SITES)])
            for variant, sites in {"no_weather": [], "auckland": ["Auckland"],
                                   "auckland_whangarei": list(SITES)}.items():
                predictors = list(x.columns) + sites
                model = HistGradientBoostingRegressor(max_iter=125, max_leaf_nodes=31,
                    learning_rate=0.08, l2_regularization=0.2, early_stopping=False, random_state=42)
                model.fit(joined.loc[train, predictors], truth[train])
                pred = model.predict(joined.loc[test, predictors])
                rows.append({
                    "horizon_hours": steps / 2, "weather": variant, "split_date_nz": split,
                    "train_n": int(train.sum()), "test_n": int(test.sum()),
                    "train_runs": w.loc[train, "init_utc"].nunique(),
                    "test_runs": w.loc[test, "init_utc"].nunique(),
                    "first_test_issue_utc": str(x.index[test].min()),
                    "last_test_issue_utc": str(x.index[test].max()),
                    "mae_mw": float(np.mean(np.abs(pred - truth[test]))),
                    "baseline_mae_mw": float(np.mean(np.abs(x.baseline_mw[test] - truth[test]))),
                })
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("fetch")
    download.add_argument("--start", default="2025-10-01")
    download.add_argument("--end", default="2025-12-31")
    download.add_argument("--lag-hours", type=int, default=8)
    download.add_argument("--output", type=Path, required=True)
    download.add_argument("--provenance", type=Path, help="Write successful response hashes, URLs, and returned grid identities")
    study = commands.add_parser("evaluate")
    study.add_argument("--archive", type=Path, required=True)
    study.add_argument("--input-demand", type=Path, default=PATHS.root / "data/snapshots/uni_demand_2023_2025.csv.gz")
    study.add_argument("--split-date", default="2025-12-01")
    study.add_argument("--output", type=Path, default=PATHS.reports / "weather_study.csv")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.start, args.end, args.output, args.lag_hours, args.provenance)
    else:
        evaluate(args.archive, args.input_demand, args.split_date, args.output)
