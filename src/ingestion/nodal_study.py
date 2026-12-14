"""Build a pinned, compact multi-node PRSS replay from the Authority's archives."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.ingestion.prss import BASE, PRSS_COLUMNS, TZ, fetch, session, trading_start
from src.models.prss_benchmark import local_midnight, make_replay

NODES = ("OTA2201", "HAY2201", "BEN2201")
PRICE_START = date(2025, 8, 1)
TRAIN_START = date(2025, 10, 1)
STOP = date(2026, 12, 1)
SNAPSHOT = Path("data/snapshots/nodal_replay.csv.gz")
MANIFEST = Path("data/snapshots/nodal_sources.json")
LAG_MINUTES = 10


def archives() -> list[str]:
    """Retrieve one extra archive for cross-midnight runs at the training boundary."""
    months = pd.period_range(PRICE_START, STOP - timedelta(days=1), freq="M")
    days = pd.date_range(TRAIN_START - timedelta(days=1), STOP, inclusive="left")
    settlements = f"{BASE}/DispatchAndPricing/FinalEnergyPrices"
    urls = []
    for month in months:
        stamp = month.strftime("%Y%m")
        if stamp == "202512":
            # The archived month covers only the 1st–30th. The Authority's
            # daily object supplies the 31st; pin both, never interpolate.
            urls.append(f"{settlements}/ByMonth/202512_FinalEnergyPrices_incomplete.csv")
            urls.append(f"{settlements}/20251231_FinalEnergyPrices.csv")
        else:
            urls.append(f"{settlements}/ByMonth/{stamp}_FinalEnergyPrices.csv")
    return urls + [f"{BASE}/ForecastPrices/PRSS/{d:%Y}/PRSS{d:%Y%m%d}.zip" for d in days]


def fetch_batch(urls: list[str], cache: Path) -> list[tuple[Path | None, dict]]:
    with session() as client:
        return [fetch(url, cache, client) for url in urls]


def read_nodes(path: Path) -> pd.DataFrame:
    """Scan compressed schedules only once; handle quoted nodes and extra columns."""
    prefixes = tuple(
        p.encode("ascii") for node in NODES for p in (node + ",", f'"{node}",')
    )
    lines = bytearray()
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if name.lower().endswith(".csv"):
                with archive.open(name) as raw:
                    lines.extend(b"".join(line for line in raw if line.startswith(prefixes)))
    if not lines:
        return pd.DataFrame(columns=["node", "target", "run", "prss"])
    rows = pd.read_csv(io.BytesIO(lines), usecols=list(range(6)), header=None)
    rows.columns = PRSS_COLUMNS
    if not rows.kind.astype(str).str.strip().eq("A").all():
        raise ValueError(f"Unexpected schedule in {path.name}")
    run = pd.to_datetime(rows.run_local, format="mixed", dayfirst=True)
    out = pd.DataFrame({
        "node": rows.node,
        "target": trading_start(rows.trading_date, rows.period),
        "run": run.dt.tz_localize(TZ, ambiguous="NaT", nonexistent="raise").dt.tz_convert("UTC"),
        "prss": pd.to_numeric(rows.price, errors="raise"),
    }).dropna(subset=["run"])
    if not np.isfinite(out.prss).all():
        raise ValueError(f"Non-finite PRSS in {path.name}")
    return out


def read_prices(path: Path) -> pd.DataFrame:
    cols = ["TradingDate", "TradingPeriod", "PointOfConnection", "DollarsPerMegawattHour"]
    raw = pd.read_csv(path, encoding="utf-8-sig", usecols=cols)
    rows = raw.loc[raw.PointOfConnection.isin(NODES)]
    out = pd.DataFrame({
        "node": rows.PointOfConnection,
        "target": trading_start(rows.TradingDate, rows.TradingPeriod),
        "final": pd.to_numeric(rows.DollarsPerMegawattHour, errors="raise"),
    })
    if not np.isfinite(out.final).all():
        raise ValueError(f"Non-finite settlement price in {path.name}")
    return out


def build(cache: Path) -> tuple[pd.DataFrame, list[dict]]:
    urls = archives()
    with ThreadPoolExecutor(max_workers=3) as pool:
        batches = [pool.submit(fetch_batch, urls[i::3], cache) for i in range(3)]
        found = {record["url"]: (path, record) for batch in batches for path, record in batch.result()}
    forecasts, prices, records = [], [], []
    for url in urls:
        path, record = found[url]
        records.append(record)
        if url.endswith(".csv"):
            if path is None:
                raise ValueError(f"Missing monthly settlement file: {url}")
            prices.append(read_prices(path))
        elif path is not None:
            forecasts.append(read_nodes(path))
    all_prices = pd.concat(prices, ignore_index=True)
    all_runs = pd.concat([f for f in forecasts if not f.empty], ignore_index=True)
    panels = []
    for node in NODES:
        runs = all_runs.loc[all_runs.node.eq(node)].drop(columns="node")
        finals = all_prices.loc[all_prices.node.eq(node)].drop(columns="node")
        if runs.empty or finals.empty:
            raise ValueError(f"No records for {node}")
        panel = make_replay(runs, finals, PRICE_START, STOP, lag_minutes=LAG_MINUTES)
        panel.insert(0, "node", node)
        panels.append(panel.drop(columns=["sin_hour", "cos_hour"]))
    return pd.concat(panels, ignore_index=True), records


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path("data/raw/nodal_study"))
    args = cli.parse_args()
    panel, records = build(args.cache)
    SNAPSHOT.parent.mkdir(exist_ok=True, parents=True)
    panel.to_csv(SNAPSHOT, index=False, lineterminator="\n", float_format="%.10g",
                 compression={"method": "gzip", "mtime": 0})
    manifest = {
        "sha256": hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest(),
        "rows": len(panel), "nodes": list(NODES), "assumed_release_lag_minutes": LAG_MINUTES,
        "grid_start_utc": local_midnight(PRICE_START).isoformat(),
        "stop_exclusive_utc": local_midnight(STOP).isoformat(),
        "archives": records,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(panel):,} rows from {len(records)} archive requests; {SNAPSHOT}")


if __name__ == "__main__":
    main()
