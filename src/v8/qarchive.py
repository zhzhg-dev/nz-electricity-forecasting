"""Construct a separate early IFS extension. Networking only with explicit --fetch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.models.annual_weather import SITES, load_archive, parse_run, run_url

DAYS = pd.date_range("2024-03-10", "2025-10-01", tz="UTC", freq="D", inclusive="left")
FIRST = pd.Timestamp("2024-03-14", tz="UTC")
COLUMNS = ["init_utc", "valid_utc", "site", "temperature_c"]
FILE = "ifs_extension.csv.gz"
INDEX = "ifs_runs.csv"


def _request(client, init):
    url = run_url(init)
    response = client.get(url, timeout=(8, 24), allow_redirects=False)
    if response.status_code == 400:
        reason = response.json().get("reason", "")
        if "run is not available" not in reason or init.strftime("%Y-%m-%dT00:00") not in reason:
            response.raise_for_status()
    elif response.status_code != 200:
        response.raise_for_status()
        raise ValueError("unexpected redirect")
    return dict(url=url, status=response.status_code, retrieved_utc=pd.Timestamp.now(tz="UTC").isoformat(),
                sha256=sha256(response.content).hexdigest(), body=response.content.decode("utf-8"))


def decode(entry, init):
    body = entry["body"].encode()
    if entry["url"] != run_url(init) or sha256(body).hexdigest() != entry["sha256"]:
        raise ValueError("corrupt response or wrong initialization")
    payload = json.loads(body)
    if entry["status"] == 400 and "run is not available" in payload.get("reason", ""):
        if init.strftime("%Y-%m-%dT00:00") not in payload["reason"]:
            raise ValueError("wrong missing run")
        return None
    if entry["status"] != 200:
        raise ValueError("unexpected response")
    data = parse_run(payload, init, lag_hours=8)[COLUMNS]
    if (len(data) != 192 or not data.groupby("site").size().eq(96).all()
            or np.isinf(data.temperature_c.to_numpy(float)).any()):
        raise ValueError("invalid two-site four-day grid")
    return data


def cached(folder, init, client=None):
    path = folder / init.strftime("%Y-%m-%d.json")
    if not path.exists():
        if client is None:
            raise FileNotFoundError(path)
        entry = _request(client, init)
        decode(entry, init)
        with path.open("x", encoding="utf8") as fh:
            json.dump(entry, fh)
        sleep(.4)
    entry = json.loads(path.read_bytes())
    return entry, decode(entry, init)


def fetch(folder):
    """Two bounded readers. Successful responses survive restarts."""
    folder.mkdir(parents=True, exist_ok=True)

    def batch(days):
        with requests.Session() as client:
            retry = Retry(total=2, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
            client.mount("https://", HTTPAdapter(max_retries=retry))
            for i, init in enumerate(days, 1):
                cached(folder, init, client)
                if i % 30 == 0 or i == len(days):
                    print(f"{days[0].date()}: {i}/{len(days)} through {init.date()}", flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(batch, [DAYS[::2], DAYS[1::2]]))


def compile_snapshot(cache, out):
    """Keep only normalized temperatures + one receipt per planned vintage."""
    rows, data = [], []
    for init in DAYS:
        receipt, table = cached(cache, init)
        entry = dict(run_utc=init, status=receipt["status"], retrieved_utc=receipt["retrieved_utc"],
                     response_sha256=receipt["sha256"], rows=0, missing=192, grid="")
        if table is not None:
            payload = json.loads(receipt["body"])
            entry.update(rows=len(table), missing=int(table.temperature_c.isna().sum()),
                         grid=";".join(f"{p['latitude']}:{p['longitude']}" for p in payload))
            data.append(table)
        rows.append(entry)
    if not data:
        raise ValueError("no historical temperatures")
    out.mkdir(exist_ok=False)
    pd.concat(data, ignore_index=True).to_csv(
        out/FILE, index=False, lineterminator="\n", compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(rows).to_csv(out/INDEX, index=False, lineterminator="\n")
    config = dict(provider="ECMWF via Open-Meteo", model="ecmwf_ifs", sites=SITES,
                  docs="https://open-meteo.com/en/docs/single-runs-api",
                  example_request=run_url(FIRST), license="https://creativecommons.org/licenses/by/4.0/",
                  changes="Hourly two-site 2m forecast temperatures, Celsius, normalized to UTC.",
                  start=str(DAYS[0]), stop=str(DAYS[-1]),
                  identity="Requested run and model; valid-hour grid checked. Model ID is not echoed.",
                  sha256={p: sha256((out/p).read_bytes()).hexdigest() for p in (INDEX, FILE)})
    (out/"ifs_manifest.json").write_bytes((json.dumps(config, indent=2)+"\n").encode())
    return load(out)


def load(folder):
    """Validate extension and pinned original archive independently; never overwrite either."""
    config = json.loads((folder/"ifs_manifest.json").read_bytes())
    if (config["model"] != "ecmwf_ifs" or config["example_request"] != run_url(FIRST)
            or config["sites"] != {name: list(coord) for name, coord in SITES.items()}):
        raise ValueError("unexpected weather request")
    for name in (INDEX, FILE):
        raw = (folder/name).read_bytes()
        if sha256(raw if name == FILE else raw.replace(b"\r\n", b"\n")).hexdigest() != config["sha256"][name]:
            raise ValueError(f"weather checksum mismatch: {name}")
    runs = pd.read_csv(folder/INDEX, parse_dates=["run_utc"])
    ok = runs.status.eq(200)
    if (not DAYS.equals(pd.DatetimeIndex(runs.run_utc)) or not runs.status.isin([200, 400]).all()
            or not runs.rows.eq(192*ok).all() or not runs.loc[~ok, "missing"].eq(192).all()
            or not runs.response_sha256.str.fullmatch("[a-f0-9]{64}").all()):
        raise ValueError("invalid extension schedule")
    data = pd.read_csv(folder/FILE, parse_dates=["init_utc", "valid_utc"])
    expected = pd.MultiIndex.from_product([DAYS[ok.to_numpy()], SITES,
                                           pd.timedelta_range("0h", periods=96, freq="h")])
    got = pd.MultiIndex.from_arrays([data.init_utc, data.site, data.valid_utc-data.init_utc])
    holes = data.temperature_c.isna().groupby(data.init_utc).sum()
    if (not expected.equals(got) or holes.tolist() != runs.loc[ok, "missing"].tolist()
            or not np.isfinite(data.temperature_c.dropna().to_numpy(float)).all()):
        raise ValueError("unexpected weather slots or missing values")
    original = load_archive()[COLUMNS]
    if data.init_utc.max() >= original.init_utc.min():
        raise ValueError("overlapping forecasts")
    return pd.concat([data, original], ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="request missing dates over the network")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("refusing to replace a snapshot")
    if args.fetch:
        fetch(args.cache)
    table = compile_snapshot(args.cache, args.output)
    print(f"{table.init_utc.nunique()} runs; {len(table)} temperatures including missing cells.")


if __name__ == "__main__":
    main()
