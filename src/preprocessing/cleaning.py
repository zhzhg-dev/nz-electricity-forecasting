"""Pipeline entry point for validation and source alignment."""

from __future__ import annotations

import json
import logging

import pandas as pd

from src.config import PATHS, load_config
from src.preprocessing.alignment import align_sources
from src.preprocessing.validation import validate_time_series, validate_weather

LOGGER = logging.getLogger(__name__)


def build_aligned_dataset() -> tuple[pd.DataFrame, dict]:
    """Load cached sources, validate them, align them, and save a report."""
    config = load_config()
    demand = pd.read_csv(PATHS.interim / "demand.csv", parse_dates=["timestamp_utc"])
    prices = pd.read_csv(PATHS.interim / "prices.csv", parse_dates=["timestamp_utc"])
    weather = pd.read_csv(PATHS.interim / "weather.csv", parse_dates=["timestamp_utc"])
    report = {
        "demand": validate_time_series(demand, "demand_mw"),
        "prices": validate_time_series(prices, "price_nzd_mwh", allow_negative=True),
        "weather": validate_weather(weather),
        "decisions": [
            "Retained all wholesale price extremes because spikes are a modelling target.",
            "Did not fill missing demand targets; affected model rows are dropped after lag construction.",
            "Forward-filled each hourly weather observation to the following half hour only.",
            "Converted EMI's 02:40/02:50 fall-back labels to distinct standard-time periods.",
        ],
    }
    aligned = align_sources(demand, prices, weather, config["project"]["timezone"])
    report["aligned"] = {
        "rows": int(len(aligned)),
        "missing_demand": int(aligned["demand_mw"].isna().sum()),
        "missing_prices": int(aligned["price_nzd_mwh"].isna().sum()),
        "missing_weather_rows": int(aligned["temperature_2m"].isna().sum()),
    }
    PATHS.processed.mkdir(parents=True, exist_ok=True)
    aligned.to_csv(PATHS.processed / "aligned.csv", index=False)
    (PATHS.reports / "data_quality_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    LOGGER.info("Aligned %s rows", len(aligned))
    return aligned, report


if __name__ == "__main__":
    build_aligned_dataset()
