"""Electricity Authority EMI report ingestion."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests

LOGGER = logging.getLogger(__name__)


def _download_report(
    base_url: str,
    report_code: str,
    params: dict[str, str],
    cache_path: Path,
    refresh: bool = False,
) -> Path:
    """Download an EMI CSV report to a local cache."""
    if cache_path.exists() and not refresh:
        LOGGER.info("Using cached EMI report: %s", cache_path)
        return cache_path

    url = f"{base_url}/Wholesale/Download/DataReport/CSV/{report_code}"
    request_params = {**params, "_rsdr": "", "_si": "v|0"}
    LOGGER.info("Downloading EMI report %s for %s to %s", report_code, params, cache_path)
    response = requests.get(
        url,
        params=request_params,
        timeout=180,
        headers={"User-Agent": "nz-electricity-forecasting/1.0"},
    )
    response.raise_for_status()
    if "text/csv" not in response.headers.get("content-type", ""):
        raise ValueError(f"Unexpected EMI content type: {response.headers.get('content-type')}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(response.content)
    metadata = {
        "source_url": response.url,
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "sha256": hashlib.sha256(response.content).hexdigest(),
        "bytes": len(response.content),
    }
    cache_path.with_suffix(cache_path.suffix + ".metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return cache_path


def _read_emi_report(path: Path) -> pd.DataFrame:
    """Read an EMI report CSV that contains a human-readable preamble."""
    text = path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    header_idx = next(
        (index for index, line in enumerate(lines) if line.startswith("Period start,")), None
    )
    if header_idx is None:
        raise ValueError(f"Could not locate EMI table header in {path}")
    frame = pd.read_csv(StringIO("\n".join(lines[header_idx:])))
    frame.columns = [column.strip() for column in frame.columns]
    return frame


def _localize_market_time(values: pd.Series, timezone: str) -> pd.Series:
    """Convert ordered NZ wall-clock trading times to UTC, preserving DST repeats."""
    naive = pd.to_datetime(values, format="%d/%m/%Y %H:%M:%S", errors="raise")
    # EMI encodes the two extra fall-back trading periods as 02:40 and 02:50.
    # They mean the second 02:00 and 02:30 respectively, after the UTC offset
    # changes from NZDT to NZST. This convention keeps the source labels unique.
    special = naive.dt.minute.isin([40, 50])
    mapped = naive.copy()
    mapped.loc[naive.dt.minute.eq(40)] = naive.loc[naive.dt.minute.eq(40)].dt.floor("h")
    mapped.loc[naive.dt.minute.eq(50)] = naive.loc[naive.dt.minute.eq(50)].dt.floor("h") + pd.Timedelta(minutes=30)
    # True selects the DST occurrence; False selects standard time. Values at
    # non-ambiguous times ignore this array.
    ambiguous = (~special).to_numpy()
    local = mapped.dt.tz_localize(timezone, ambiguous=ambiguous, nonexistent="raise")
    return local.dt.tz_convert("UTC")


def download_demand(config: dict[str, Any], raw_dir: Path, refresh: bool = False) -> Path:
    """Download regional, half-hourly demand from the official EMI report."""
    data = config["data"]
    return _download_report(
        data["emi_base_url"],
        data["demand_report_code"],
        {
            "DateFrom": data["start_date"].replace("-", ""),
            "DateTo": data["end_date"].replace("-", ""),
            "RegionType": "ZONE",
            "TimeScale": "TP",
            "Show": "Gwh",
        },
        raw_dir / "emi_demand.csv",
        refresh,
    )


def download_prices(config: dict[str, Any], raw_dir: Path, refresh: bool = False) -> Path:
    """Download regional, half-hourly final prices from the official EMI report."""
    data = config["data"]
    return _download_report(
        data["emi_base_url"],
        data["price_report_code"],
        {
            "DateFrom": data["start_date"].replace("-", ""),
            "DateTo": data["end_date"].replace("-", ""),
            "RegionType": "ZONE",
            "TimeScale": "TP",
            "WeightedBy": "SIMPLE",
        },
        raw_dir / "emi_prices.csv",
        refresh,
    )


def load_demand(path: Path, region_id: str, timezone: str) -> pd.DataFrame:
    """Parse and convert half-hourly GWh demand to average MW."""
    frame = _read_emi_report(path)
    expected = {"Period start", "Region ID", "Demand (GWh)"}
    if not expected.issubset(frame.columns):
        raise ValueError(f"EMI demand schema changed; missing {expected - set(frame.columns)}")
    frame = frame.loc[frame["Region ID"] == region_id].copy()
    frame["timestamp_utc"] = _localize_market_time(frame["Period start"], timezone)
    frame["demand_gwh"] = pd.to_numeric(frame["Demand (GWh)"], errors="coerce")
    frame["demand_mw"] = frame["demand_gwh"] * 2_000.0
    return frame[["timestamp_utc", "demand_mw"]].sort_values("timestamp_utc").reset_index(drop=True)


def load_prices(path: Path, region_id: str, timezone: str) -> pd.DataFrame:
    """Parse final regional wholesale prices."""
    frame = _read_emi_report(path)
    price_column = next((column for column in frame if "Price ($/MWh)" in column), None)
    expected = {"Period start", "Region ID"}
    if not expected.issubset(frame.columns) or price_column is None:
        raise ValueError(f"EMI price schema changed; columns were {frame.columns.tolist()}")
    frame = frame.loc[frame["Region ID"] == region_id].copy()
    frame["timestamp_utc"] = _localize_market_time(frame["Period start"], timezone)
    frame["price_nzd_mwh"] = pd.to_numeric(frame[price_column], errors="coerce")
    return frame[["timestamp_utc", "price_nzd_mwh"]].sort_values("timestamp_utc").reset_index(drop=True)
