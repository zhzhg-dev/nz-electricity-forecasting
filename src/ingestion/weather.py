"""Open-Meteo historical weather ingestion for Auckland."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

LOGGER = logging.getLogger(__name__)


def download_weather(config: dict[str, Any], raw_dir: Path, refresh: bool = False) -> Path:
    """Download hourly historical weather in UTC without an API key."""
    cache_path = raw_dir / "open_meteo_auckland.json"
    if cache_path.exists() and not refresh:
        LOGGER.info("Using cached Open-Meteo response: %s", cache_path)
        return cache_path
    data = config["data"]
    weather = data["weather"]
    start = pd.Timestamp(data["start_date"]) - pd.Timedelta(days=1)
    end = pd.Timestamp(data["end_date"]) + pd.Timedelta(days=1)
    params = {
        "latitude": weather["latitude"],
        "longitude": weather["longitude"],
        # EMI dates are NZ local dates; request a UTC buffer at both ends.
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "hourly": ",".join(weather["variables"]),
        "timezone": "UTC",
    }
    LOGGER.info("Downloading Open-Meteo weather for %s", weather["name"])
    response = requests.get(data["weather_url"], params=params, timeout=180)
    response.raise_for_status()
    payload = response.content
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(payload)
    cache_path.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "source_url": response.url,
                "downloaded_at_utc": datetime.now(UTC).isoformat(),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return cache_path


def load_weather(path: Path) -> pd.DataFrame:
    """Parse Open-Meteo JSON into an hourly UTC frame with stable names."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "hourly" not in payload or "time" not in payload["hourly"]:
        raise ValueError(f"Open-Meteo schema changed: {payload.keys()}")
    frame = pd.DataFrame(payload["hourly"])
    frame["timestamp_utc"] = pd.to_datetime(frame.pop("time"), utc=True)
    required = {
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "apparent_temperature",
    }
    if not required.issubset(frame.columns):
        raise ValueError(f"Open-Meteo schema changed; missing {required - set(frame.columns)}")
    return frame.sort_values("timestamp_utc").reset_index(drop=True)


def main() -> None:
    from src.config import PATHS, load_config

    config = load_config()
    PATHS.create()
    path = download_weather(config, PATHS.raw)
    frame = load_weather(path)
    frame.to_csv(PATHS.interim / "weather.csv", index=False)
    print(f"Saved {len(frame):,} weather rows to {PATHS.interim / 'weather.csv'}")


if __name__ == "__main__":
    main()
