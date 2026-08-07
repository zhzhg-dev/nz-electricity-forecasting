"""Post-holdout error analysis and compact project summary."""

from __future__ import annotations

import json

import holidays
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from src.config import PATHS, load_config


def build_analysis_reports() -> dict:
    """Analyse model errors without feeding results back into model selection."""
    config = load_config()
    demand = pd.read_csv(PATHS.processed / "demand_predictions.csv", parse_dates=["target_timestamp_utc"])
    spike = pd.read_csv(PATHS.processed / "spike_predictions.csv", parse_dates=["target_timestamp_utc"])
    aligned = pd.read_csv(PATHS.processed / "aligned.csv", parse_dates=["timestamp_utc"])
    quality = json.loads((PATHS.reports / "data_quality_report.json").read_text(encoding="utf-8"))
    spike_metrics = json.loads((PATHS.reports / "spike_metrics.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(PATHS.reports / "demand_metrics.csv")
    selected = metrics[metrics["selected"].astype(str).str.lower().eq("true")]

    one_hour = demand[demand["horizon"] == "1 hour"].merge(
        aligned.rename(columns={"timestamp_utc": "target_timestamp_utc"})[
            ["target_timestamp_utc", "temperature_2m"]
        ],
        on="target_timestamp_utc",
        how="left",
    )
    local = one_hour["target_timestamp_utc"].dt.tz_convert(config["project"]["timezone"])
    one_hour["absolute_error_mw"] = (one_hour["target_demand_mw"] - one_hour["prediction_mw"]).abs()
    one_hour["hour"] = local.dt.hour
    one_hour["is_peak"] = one_hour["hour"].between(7, 9) | one_hour["hour"].between(17, 19)
    one_hour["is_weekend"] = local.dt.dayofweek >= 5
    one_hour["is_winter"] = local.dt.month.isin([6, 7, 8])
    one_hour["is_cold"] = one_hour["temperature_2m"] <= 10
    nz_holidays = holidays.country_holidays("NZ", years=[2025])
    one_hour["is_holiday"] = local.dt.date.map(lambda value: value in nz_holidays)
    training_high_demand = float(
        aligned.loc[aligned["timestamp_utc"] < pd.Timestamp("2025-01-01", tz="UTC"), "demand_mw"].quantile(0.95)
    )
    one_hour["is_high_demand"] = one_hour["target_demand_mw"] >= training_high_demand
    segment_rows = []
    segments = {
        "all": pd.Series(True, index=one_hour.index),
        "peak_hours": one_hour["is_peak"],
        "weekends": one_hour["is_weekend"],
        "public_holidays": one_hour["is_holiday"],
        "winter": one_hour["is_winter"],
        "temperature_at_or_below_10c": one_hour["is_cold"],
        "high_demand_above_training_p95": one_hour["is_high_demand"],
    }
    for name, mask in segments.items():
        values = one_hour.loc[mask, "absolute_error_mw"]
        segment_rows.append(
            {
                "segment": name,
                "observations": int(len(values)),
                "mae_mw": float(values.mean()),
                "p95_absolute_error_mw": float(values.quantile(0.95)),
            }
        )
    segment_frame = pd.DataFrame(segment_rows)
    segment_frame.to_csv(PATHS.reports / "error_analysis.csv", index=False)

    interval_rows = []
    for horizon, group in demand.groupby("horizon", sort=False):
        covered = group["target_demand_mw"].between(group["lower_mw"], group["upper_mw"])
        interval_rows.append(
            {
                "horizon": horizon,
                "observations": int(len(group)),
                "empirical_coverage": float(covered.mean()),
                "mean_interval_width_mw": float((group["upper_mw"] - group["lower_mw"]).mean()),
            }
        )
    interval_frame = pd.DataFrame(interval_rows)
    interval_frame.to_csv(PATHS.reports / "interval_coverage.csv", index=False)

    decision_cutoff = spike_metrics["decision_cutoff_selected_on_validation"]
    spike["predicted_spike"] = spike["spike_probability"] >= decision_cutoff
    false_negatives = spike[(spike["is_spike"] == 1) & ~spike["predicted_spike"]].sort_values(
        "target_price_nzd_mwh", ascending=False
    )
    false_positives = spike[(spike["is_spike"] == 0) & spike["predicted_spike"]].sort_values(
        "spike_probability", ascending=False
    )
    pd.concat(
        [
            false_negatives.head(10).assign(error_type="false_negative"),
            false_positives.head(10).assign(error_type="false_positive"),
        ]
    ).to_csv(PATHS.reports / "spike_error_examples.csv", index=False)

    summary = {
        "data": {
            "region": config["data"]["region_name"],
            "local_date_range": [config["data"]["start_date"], config["data"]["end_date"]],
            "market_rows": int(quality["aligned"]["rows"]),
            "demand_missing": int(quality["aligned"]["missing_demand"]),
            "price_missing": int(quality["aligned"]["missing_prices"]),
            "weather_missing_after_alignment": int(quality["aligned"]["missing_weather_rows"]),
        },
        "splits": {
            "walk_forward_validation_blocks": [
                "2023-07-01 to 2023-12-31",
                "2024-01-01 to 2024-06-30",
                "2024-07-01 to 2024-12-31",
            ],
            "final_training_end_exclusive": config["validation"]["test_start"],
            "holdout": "2025-07-01 to 2025-12-31",
        },
        "demand_selected_models": selected.to_dict(orient="records"),
        "interval_coverage": interval_frame.to_dict(orient="records"),
        "one_hour_error_segments": segment_frame.to_dict(orient="records"),
        "spike": {
            **spike_metrics,
            "brier_score": float(brier_score_loss(spike["is_spike"], spike["spike_probability"])),
            "false_negatives_at_0_5": int(len(false_negatives)),
            "false_positives_at_0_5": int(len(false_positives)),
            "largest_missed_spike_nzd_mwh": (
                None if false_negatives.empty else float(false_negatives["target_price_nzd_mwh"].max())
            ),
        },
        "interpretation_note": "Feature importance and sensitivity explain model behaviour, not causality.",
    }
    (PATHS.reports / "project_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    build_analysis_reports()
