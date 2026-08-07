"""Strong seasonal naive baselines."""

from __future__ import annotations

import pandas as pd

from src.models.evaluate import demand_metrics


def evaluate_baselines(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Evaluate previous-period, previous-day and previous-week forecasts."""
    output: dict[str, dict[str, float]] = {}
    for column in (
        "baseline_previous_period",
        "baseline_previous_day",
        "baseline_previous_week",
    ):
        valid = frame[["target_demand_mw", column]].dropna()
        output[column.removeprefix("baseline_")] = demand_metrics(
            valid["target_demand_mw"].to_numpy(), valid[column].to_numpy()
        )
    return output
