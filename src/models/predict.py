"""Saved-artifact inference helpers used by the dashboard."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


def predict_demand(artifact_path: Path, rows: pd.DataFrame) -> pd.DataFrame:
    """Generate forecasts and empirical intervals from a saved artifact."""
    artifact = joblib.load(artifact_path)
    prediction = artifact["model"].predict(rows[artifact["features"]])
    width = artifact["interval_width"]
    return pd.DataFrame(
        {"prediction_mw": prediction, "lower_mw": prediction - width, "upper_mw": prediction + width},
        index=rows.index,
    )


def predict_spike_probability(artifact_path: Path, rows: pd.DataFrame) -> pd.Series:
    """Generate calibrated-like class probabilities from a saved classifier."""
    artifact = joblib.load(artifact_path)
    return pd.Series(
        artifact["model"].predict_proba(rows[artifact["features"]])[:, 1], index=rows.index
    )
