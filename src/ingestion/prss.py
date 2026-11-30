"""Read the Electricity Authority's archived nodal PRSS schedules and final prices."""

from __future__ import annotations

import hashlib
import io
import os
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://emidatasets.blob.core.windows.net/publicdata/Datasets/Wholesale"
TZ = "Pacific/Auckland"
HALF_HOUR = pd.Timedelta(minutes=30)
PRSS_COLUMNS = ["node", "trading_date", "period", "price", "run_local", "kind"]


def session() -> requests.Session:
    client = requests.Session()
    client.mount("https://", HTTPAdapter(max_retries=Retry(
        total=2, backoff_factor=0.4, status_forcelist=(429, 502, 503, 504),
        respect_retry_after_header=False,
    )))
    return client


def fetch(url: str, cache: Path, client: requests.Session) -> tuple[Path | None, dict]:
    """Store complete objects atomically. A genuine 404 remains an explicit gap."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / url.rsplit("/", 1)[-1]
    if not path.is_file():
        with client.get(url, timeout=(10, 30), stream=True) as response:
            if response.status_code == 404:
                return None, {"url": url, "status": 404}
            response.raise_for_status()
            with NamedTemporaryFile(dir=cache, delete=False) as tmp:
                temp = Path(tmp.name)
                try:
                    for block in response.iter_content(256 * 1024):
                        tmp.write(block)
                except BaseException:
                    tmp.close()
                    temp.unlink(missing_ok=True)
                    raise
            os.replace(temp, path)
    with path.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    return path, {"url": url, "sha256": checksum, "bytes": path.stat().st_size}


def trading_start(days: pd.Series, periods: pd.Series) -> pd.Series:
    """Enumerate elapsed half hours from NZ midnight, including 46/50-slot days."""
    values = days.astype(str).str.strip()
    iso = values.str.match(r"^\d{4}-")
    local_dates = pd.Series(pd.NaT, index=days.index, dtype="datetime64[ns]")
    local_dates.loc[iso] = pd.to_datetime(values.loc[iso], format="ISO8601")
    local_dates.loc[~iso] = pd.to_datetime(values.loc[~iso], dayfirst=True, format="mixed")
    midnight = local_dates.dt.normalize()
    first = midnight.dt.tz_localize(TZ).dt.tz_convert("UTC")
    tomorrow = (midnight + pd.Timedelta(days=1)).dt.tz_localize(TZ).dt.tz_convert("UTC")
    p = pd.to_numeric(periods, errors="raise")
    if (p.isna() | (p % 1 != 0) | (p < 1) | (p > (tomorrow - first) / HALF_HOUR)).any():
        raise ValueError("Invalid trading period for NZ local date")
    return first + pd.to_timedelta((p - 1) * 30, unit="min")


def read_prss(path: Path, node: str) -> pd.DataFrame:
    """Read the six documented fields; real files may append a seventh field."""
    parts = []
    prefix = node.encode("ascii") + b","
    quoted_prefix = b'"' + node.encode("ascii") + b'",'
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".csv"):
                continue
            with archive.open(name) as raw:
                lines = b"".join(line for line in raw if line.startswith((prefix, quoted_prefix)))
            if lines:
                fields = pd.read_csv(io.BytesIO(lines), usecols=list(range(6)), header=None)
                fields.columns = PRSS_COLUMNS
                parts.append(fields)
    if not parts:
        return pd.DataFrame(columns=["target", "run", "prss"])
    frame = pd.concat(parts, ignore_index=True)
    if not (frame.kind.astype(str).str.strip() == "A").all():
        raise ValueError(f"Unexpected price schedule in {path.name}")
    # Run timestamps are unoffset wall clocks. A fall-back 02:xx run has two
    # possible instants; dropping it is safer than picking the earlier one.
    run = pd.to_datetime(frame.run_local, format="mixed", dayfirst=True)
    out = pd.DataFrame({
        "target": trading_start(frame.trading_date, frame.period),
        "run": run.dt.tz_localize(TZ, ambiguous="NaT", nonexistent="raise").dt.tz_convert("UTC"),
        "prss": pd.to_numeric(frame.price, errors="raise"),
    }).dropna(subset=["run"])
    if not np.isfinite(out.prss).all():
        raise ValueError(f"Non-finite PRSS prices in {path.name}")
    return out


def read_final(path: Path, node: str) -> pd.DataFrame:
    names = ["TradingDate", "TradingPeriod", "PointOfConnection", "DollarsPerMegawattHour"]
    data = pd.read_csv(path, usecols=names, encoding="utf-8-sig")
    rows = data.loc[data.PointOfConnection.eq(node)].copy()
    out = pd.DataFrame({
        "target": trading_start(rows.TradingDate, rows.TradingPeriod),
        "final": pd.to_numeric(rows.DollarsPerMegawattHour, errors="raise"),
    })
    if not np.isfinite(out.final).all():
        raise ValueError(f"Non-finite final prices in {path.name}")
    return out


def collect(start: date, stop: date, node: str, cache: Path) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Fetch exact official URLs; stop is exclusive. Include a vintage warm-up day."""
    finals, forecasts, manifest = [], [], []
    with session() as client:
        months = pd.period_range(start, stop - timedelta(days=1), freq="M")
        for month in months:
            stamp = month.strftime("%Y%m")
            url = f"{BASE}/DispatchAndPricing/FinalEnergyPrices/ByMonth/{stamp}_FinalEnergyPrices.csv"
            file, record = fetch(url, cache, client)
            manifest.append(record)
            if file is None:
                raise ValueError(f"Complete monthly final prices unavailable: {url}")
            finals.append(read_final(file, node))
        for day in pd.date_range(start - timedelta(days=1), stop, inclusive="left", freq="D"):
            url = f"{BASE}/ForecastPrices/PRSS/{day:%Y}/PRSS{day:%Y%m%d}.zip"
            file, record = fetch(url, cache, client)
            manifest.append(record)
            if file is not None:
                rows = read_prss(file, node)
                if not rows.empty:
                    forecasts.append(rows)
    if not forecasts:
        raise ValueError(f"No official PRSS rows found for node {node}")
    return pd.concat(forecasts, ignore_index=True), pd.concat(finals, ignore_index=True), manifest
