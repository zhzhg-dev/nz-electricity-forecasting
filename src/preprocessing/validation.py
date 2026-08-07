"""Data-quality checks that preserve legitimate market extremes."""

from __future__ import annotations

from typing import Any

import pandas as pd


def validate_time_series(
    frame: pd.DataFrame,
    value_column: str,
    expected_frequency: str = "30min",
    allow_negative: bool = False,
) -> dict[str, Any]:
    """Return a serialisable quality profile without silently changing data."""
    required = {"timestamp_utc", value_column}
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    timestamps = pd.to_datetime(frame["timestamp_utc"], utc=True)
    numeric = pd.to_numeric(frame[value_column], errors="coerce")
    expected = pd.date_range(timestamps.min(), timestamps.max(), freq=expected_frequency, tz="UTC")
    actual = pd.DatetimeIndex(timestamps.dropna().unique())
    return {
        "rows": int(len(frame)),
        "start_utc": timestamps.min().isoformat(),
        "end_utc": timestamps.max().isoformat(),
        "duplicate_timestamps": int(timestamps.duplicated().sum()),
        "missing_expected_periods": int(len(expected.difference(actual))),
        "non_monotonic": bool(not timestamps.is_monotonic_increasing),
        "missing_values": int(numeric.isna().sum()),
        "non_numeric_values": int(pd.to_numeric(frame[value_column], errors="coerce").isna().sum()),
        "negative_values": int((numeric < 0).sum()),
        "negative_allowed": allow_negative,
        "minimum": None if numeric.dropna().empty else float(numeric.min()),
        "median": None if numeric.dropna().empty else float(numeric.median()),
        "maximum": None if numeric.dropna().empty else float(numeric.max()),
        "p99_9": None if numeric.dropna().empty else float(numeric.quantile(0.999)),
    }


def validate_weather(frame: pd.DataFrame) -> dict[str, Any]:
    """Validate expected hourly weather schema and coverage."""
    variables = [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "apparent_temperature",
    ]
    missing_columns = sorted(set(variables + ["timestamp_utc"]) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing weather columns: {missing_columns}")
    timestamps = pd.to_datetime(frame["timestamp_utc"], utc=True)
    expected = pd.date_range(timestamps.min(), timestamps.max(), freq="h", tz="UTC")
    return {
        "rows": int(len(frame)),
        "start_utc": timestamps.min().isoformat(),
        "end_utc": timestamps.max().isoformat(),
        "duplicate_timestamps": int(timestamps.duplicated().sum()),
        "missing_expected_periods": int(len(expected.difference(pd.DatetimeIndex(timestamps)))),
        "missing_by_variable": {column: int(frame[column].isna().sum()) for column in variables},
        "units": {
            "temperature_2m": "degrees C",
            "relative_humidity_2m": "%",
            "precipitation": "mm",
            "wind_speed_10m": "km/h",
            "apparent_temperature": "degrees C",
        },
    }
