"""Named feature groups for reproducible ablation."""

from __future__ import annotations

from typing import Any

from src.features.build_features import WEATHER_FEATURES


CALENDAR_FEATURES = [
    "target_hour",
    "target_day_of_week",
    "target_month",
    "target_quarter",
    "target_is_weekend",
    "target_is_holiday",
    "sin_hour",
    "cos_hour",
    "sin_day_of_week",
    "cos_day_of_week",
]


def demand_feature_groups(config: dict[str, Any]) -> dict[str, list[str]]:
    """Build cumulative feature groups used for the demand ablation study."""
    lag_features = ["demand_now", "demand_change_1"]
    lag_features += [f"demand_lag_{lag}" for lag in config["features"]["demand_lags"]]
    lag_features += [
        f"demand_rolling_mean_{window}" for window in config["features"]["rolling_windows"]
    ]
    lag_features += ["demand_rolling_std_48"]
    market_features = ["price_now", "price_change_1", "price_rolling_mean_12", "price_rolling_std_48"]
    market_features += [f"price_lag_{lag}" for lag in config["features"]["price_lags"]]
    return {
        "calendar": CALENDAR_FEATURES,
        "calendar_lags": CALENDAR_FEATURES + lag_features,
        "calendar_lags_weather": CALENDAR_FEATURES + lag_features + WEATHER_FEATURES,
        "full_market": CALENDAR_FEATURES + lag_features + WEATHER_FEATURES + market_features,
    }


def spike_features(config: dict[str, Any]) -> list[str]:
    """Features known at the forecast origin for price-spike classification."""
    groups = demand_feature_groups(config)
    return groups["full_market"]
