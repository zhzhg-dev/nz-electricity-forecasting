"""Feature construction for multiple forecast horizons."""

from __future__ import annotations

from typing import Any

import holidays
import numpy as np
import pandas as pd

from src.config import PATHS, load_config


WEATHER_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "apparent_temperature",
    "temperature_change_1h",
    "heating_degrees",
    "cooling_degrees",
]


def add_historical_features(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Add features using only values known at or before each prediction origin."""
    result = frame.copy()
    result["timestamp_utc"] = pd.to_datetime(result["timestamp_utc"], utc=True)
    local = result["timestamp_utc"].dt.tz_convert(config["project"]["timezone"])
    result["origin_hour"] = local.dt.hour + local.dt.minute / 60
    result["origin_day_of_week"] = local.dt.dayofweek
    result["origin_month"] = local.dt.month
    result["origin_is_weekend"] = (local.dt.dayofweek >= 5).astype(int)

    for lag in config["features"]["demand_lags"]:
        result[f"demand_lag_{lag}"] = result["demand_mw"].shift(lag)
    for lag in config["features"]["price_lags"]:
        result[f"price_lag_{lag}"] = result["price_nzd_mwh"].shift(lag)
    result["demand_now"] = result["demand_mw"]
    result["price_now"] = result["price_nzd_mwh"]
    result["demand_change_1"] = result["demand_mw"].diff()
    result["price_change_1"] = result["price_nzd_mwh"].diff()

    for window in config["features"]["rolling_windows"]:
        # Shift first so the window cannot contain the row being described.
        result[f"demand_rolling_mean_{window}"] = (
            result["demand_mw"].shift(1).rolling(window, min_periods=window).mean()
        )
    result["demand_rolling_std_48"] = (
        result["demand_mw"].shift(1).rolling(48, min_periods=48).std()
    )
    result["price_rolling_mean_12"] = (
        result["price_nzd_mwh"].shift(1).rolling(12, min_periods=12).mean()
    )
    result["price_rolling_std_48"] = (
        result["price_nzd_mwh"].shift(1).rolling(48, min_periods=48).std()
    )
    result["temperature_change_1h"] = result["temperature_2m"].diff(2)
    result["heating_degrees"] = np.maximum(18.0 - result["temperature_2m"], 0.0)
    result["cooling_degrees"] = np.maximum(result["temperature_2m"] - 20.0, 0.0)
    return result


def add_target_calendar(frame: pd.DataFrame, horizon: int, timezone: str) -> pd.DataFrame:
    """Add deterministic calendar features for the forecasted period."""
    result = frame.copy()
    target_time = result["timestamp_utc"] + pd.to_timedelta(horizon * 30, unit="min")
    local = target_time.dt.tz_convert(timezone)
    hour = local.dt.hour + local.dt.minute / 60
    day = local.dt.dayofweek
    nz_holidays = holidays.country_holidays("NZ", years=sorted(local.dt.year.unique()))
    result["target_hour"] = hour
    result["target_day_of_week"] = day
    result["target_month"] = local.dt.month
    result["target_quarter"] = local.dt.quarter
    result["target_is_weekend"] = (day >= 5).astype(int)
    result["target_is_holiday"] = local.dt.date.map(lambda value: int(value in nz_holidays))
    result["sin_hour"] = np.sin(2 * np.pi * hour / 24)
    result["cos_hour"] = np.cos(2 * np.pi * hour / 24)
    result["sin_day_of_week"] = np.sin(2 * np.pi * day / 7)
    result["cos_day_of_week"] = np.cos(2 * np.pi * day / 7)
    return result


def build_model_frame(base: pd.DataFrame, horizon: int, config: dict[str, Any]) -> pd.DataFrame:
    """Build supervised rows at a prediction origin for a future target."""
    frame = add_target_calendar(base, horizon, config["project"]["timezone"])
    frame["target_timestamp_utc"] = frame["timestamp_utc"].shift(-horizon)
    frame["target_demand_mw"] = frame["demand_mw"].shift(-horizon)
    frame["target_price_nzd_mwh"] = frame["price_nzd_mwh"].shift(-horizon)
    # Baselines are values available at the origin corresponding to target-time
    # previous-period/day/week observations.
    frame["baseline_previous_period"] = frame["demand_mw"]
    frame["baseline_previous_day"] = frame["demand_mw"].shift(max(48 - horizon, 0))
    frame["baseline_previous_week"] = frame["demand_mw"].shift(max(336 - horizon, 0))
    return frame


def build_and_save_features() -> pd.DataFrame:
    """Create reusable historical features from the aligned dataset."""
    config = load_config()
    aligned = pd.read_csv(PATHS.processed / "aligned.csv", parse_dates=["timestamp_utc"])
    featured = add_historical_features(aligned, config)
    featured.to_csv(PATHS.processed / "features.csv", index=False)
    return featured


if __name__ == "__main__":
    build_and_save_features()
