import numpy as np
import pandas as pd

from src.features.build_features import add_historical_features, build_model_frame


def _config() -> dict:
    return {
        "project": {"timezone": "Pacific/Auckland"},
        "features": {
            "demand_lags": [1, 2],
            "price_lags": [1],
            "rolling_windows": [3],
        },
    }


def _frame(rows: int = 10) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp_utc": pd.date_range("2023-01-01", periods=rows, freq="30min", tz="UTC"),
            "demand_mw": np.arange(rows, dtype=float),
            "price_nzd_mwh": np.arange(rows, dtype=float) + 100,
            "temperature_2m": np.full(rows, 18.0),
            "relative_humidity_2m": np.full(rows, 70.0),
            "precipitation": np.zeros(rows),
            "wind_speed_10m": np.full(rows, 12.0),
            "apparent_temperature": np.full(rows, 17.0),
        }
    )


def test_lags_and_rolling_use_only_prior_rows() -> None:
    featured = add_historical_features(_frame(), _config())
    assert featured.loc[3, "demand_lag_1"] == 2.0
    assert featured.loc[3, "demand_rolling_mean_3"] == 1.0
    changed = _frame()
    changed.loc[3, "demand_mw"] = 9999
    featured_changed = add_historical_features(changed, _config())
    assert featured_changed.loc[3, "demand_rolling_mean_3"] == 1.0


def test_future_target_shift_matches_horizon() -> None:
    base = add_historical_features(_frame(), _config())
    supervised = build_model_frame(base, 2, _config())
    assert supervised.loc[0, "target_demand_mw"] == 2.0
    assert supervised.loc[0, "target_timestamp_utc"] == base.loc[2, "timestamp_utc"]
