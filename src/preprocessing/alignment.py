"""Leakage-aware alignment across market and weather frequencies."""

from __future__ import annotations

import pandas as pd


def align_sources(
    demand: pd.DataFrame,
    prices: pd.DataFrame,
    weather: pd.DataFrame,
    timezone: str,
) -> pd.DataFrame:
    """Join half-hourly market data with the latest observed hourly weather."""
    market = demand.merge(prices, on="timestamp_utc", how="outer", validate="one_to_one")
    market["timestamp_utc"] = pd.to_datetime(market["timestamp_utc"], utc=True)
    market = market.sort_values("timestamp_utc").set_index("timestamp_utc")

    weather = weather.copy()
    weather["timestamp_utc"] = pd.to_datetime(weather["timestamp_utc"], utc=True)
    weather = weather.sort_values("timestamp_utc").set_index("timestamp_utc")
    # A measured hourly weather value is treated as valid for that hour's two
    # half-hourly trading periods. No target value is filled or interpolated.
    half_hourly_weather = weather.resample("30min").ffill(limit=1)
    merged = market.join(half_hourly_weather, how="left")
    merged["timestamp_local"] = merged.index.tz_convert(timezone)
    return merged.reset_index()
