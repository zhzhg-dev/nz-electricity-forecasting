import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.features.build_features import add_historical_features, build_model_frame
from src.models.features import demand_feature_groups


def test_sample_pipeline_builds_features_and_prediction() -> None:
    rows = 500
    rng = np.random.default_rng(42)
    timestamp = pd.date_range("2023-01-01", periods=rows, freq="30min", tz="UTC")
    hour = timestamp.hour.to_numpy()
    frame = pd.DataFrame(
        {
            "timestamp_utc": timestamp,
            "demand_mw": 1300 + 180 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 10, rows),
            "price_nzd_mwh": 100 + rng.normal(0, 8, rows),
            "temperature_2m": 17 + np.sin(2 * np.pi * hour / 24),
            "relative_humidity_2m": 70 + rng.normal(0, 2, rows),
            "precipitation": np.zeros(rows),
            "wind_speed_10m": np.full(rows, 12.0),
            "apparent_temperature": 16 + np.sin(2 * np.pi * hour / 24),
        }
    )
    config = {
        "project": {"timezone": "Pacific/Auckland"},
        "features": {
            "demand_lags": [1, 2, 3, 6, 12, 48, 96, 336],
            "price_lags": [1, 2, 6, 12, 48, 336],
            "rolling_windows": [6, 12, 48, 336],
        },
    }
    base = add_historical_features(frame, config)
    features = demand_feature_groups(config)["calendar_lags_weather"]
    model_frame = build_model_frame(base, 2, config).dropna(
        subset=features + ["target_demand_mw"]
    )
    train, test = model_frame.iloc[:-10], model_frame.iloc[-10:]
    model = HistGradientBoostingRegressor(max_iter=20, random_state=42)
    model.fit(train[features], train["target_demand_mw"])
    predictions = model.predict(test[features])
    assert predictions.shape == (10,)
    assert np.isfinite(predictions).all()
