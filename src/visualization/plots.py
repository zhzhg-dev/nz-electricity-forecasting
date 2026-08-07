"""Generate publication-quality figures from saved real results."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

from src.config import PATHS, load_config


BLUE = "#176B87"
ORANGE = "#E07A5F"
GREEN = "#2A9D8F"
DARK = "#263238"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F7F9FB",
            "axes.edgecolor": "#D8DEE4",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
            "axes.titleweight": "bold",
        }
    )


def _save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(PATHS.figures / name, dpi=160, bbox_inches="tight")
    plt.close()


def create_all_figures() -> None:
    """Create all README and dashboard figures from generated artifacts."""
    _style()
    config = load_config()
    PATHS.figures.mkdir(parents=True, exist_ok=True)
    aligned = pd.read_csv(PATHS.processed / "aligned.csv", parse_dates=["timestamp_utc"])
    local = aligned["timestamp_utc"].dt.tz_convert(config["project"]["timezone"])
    aligned["hour"] = local.dt.hour + local.dt.minute / 60
    aligned["weekday"] = local.dt.day_name()
    aligned["month"] = local.dt.month
    features = pd.read_csv(PATHS.processed / "features.csv", parse_dates=["timestamp_utc"])
    demo_start = aligned["timestamp_utc"].max() - pd.Timedelta(days=config["app"]["demo_days"])
    features.loc[features["timestamp_utc"] >= demo_start].to_csv(
        PATHS.processed / "dashboard_data.csv", index=False
    )

    recent = aligned.tail(48 * 14)
    plt.figure(figsize=(11, 4))
    plt.plot(recent["timestamp_utc"], recent["demand_mw"], color=BLUE, linewidth=1.2)
    plt.title("Upper North Island demand — final 14 days of the study period")
    plt.ylabel("Demand (MW)")
    plt.xlabel("UTC")
    _save("demand_timeseries.png")

    hourly = aligned.groupby("hour")["demand_mw"].agg(["mean", "std"])
    plt.figure(figsize=(9, 4.5))
    plt.plot(hourly.index, hourly["mean"], color=BLUE, linewidth=2)
    plt.fill_between(
        hourly.index,
        hourly["mean"] - hourly["std"],
        hourly["mean"] + hourly["std"],
        color=BLUE,
        alpha=0.15,
        label="±1 standard deviation",
    )
    plt.title("Demand profile by local time of day")
    plt.xlabel("Pacific/Auckland hour")
    plt.ylabel("Demand (MW)")
    plt.legend(frameon=False)
    _save("demand_by_hour.png")

    monthly = aligned.groupby("month")["demand_mw"].mean()
    plt.figure(figsize=(9, 4.5))
    plt.bar(monthly.index, monthly.values, color=BLUE)
    plt.xticks(range(1, 13))
    plt.title("Average demand by month")
    plt.xlabel("Month")
    plt.ylabel("Demand (MW)")
    _save("seasonal_demand.png")

    sample = aligned.dropna(subset=["temperature_2m", "demand_mw"]).sample(
        12000, random_state=config["project"]["random_seed"]
    )
    plt.figure(figsize=(8, 5))
    plt.hexbin(sample["temperature_2m"], sample["demand_mw"], gridsize=45, cmap="Blues", mincnt=1)
    plt.colorbar(label="Observations")
    plt.title("Auckland temperature vs Upper North Island demand")
    plt.xlabel("Temperature at 2 m (°C)")
    plt.ylabel("Demand (MW)")
    _save("temperature_vs_demand.png")

    missing = aligned.set_index("timestamp_utc")["demand_mw"].isna().resample("MS").sum()
    plt.figure(figsize=(10, 4))
    plt.bar(missing.index, missing.values, width=22, color=ORANGE)
    plt.title("Missing demand observations by month")
    plt.ylabel("Missing half-hour periods")
    plt.xlabel("Month")
    _save("missing_data.png")

    demand_predictions = pd.read_csv(
        PATHS.processed / "demand_predictions.csv", parse_dates=["target_timestamp_utc"]
    )
    one_hour = demand_predictions[demand_predictions["horizon"] == "1 hour"].tail(48 * 14)
    plt.figure(figsize=(11, 4.5))
    plt.plot(one_hour["target_timestamp_utc"], one_hour["target_demand_mw"], label="Actual", color=DARK)
    plt.plot(one_hour["target_timestamp_utc"], one_hour["prediction_mw"], label="Forecast", color=BLUE)
    plt.fill_between(
        one_hour["target_timestamp_utc"],
        one_hour["lower_mw"],
        one_hour["upper_mw"],
        color=BLUE,
        alpha=0.15,
        label="90% empirical interval",
    )
    plt.title("One-hour demand forecast — final 14 holdout days")
    plt.ylabel("Demand (MW)")
    plt.xlabel("UTC")
    plt.legend(frameon=False, ncol=3)
    _save("forecast_vs_actual.png")

    residual = one_hour["target_demand_mw"] - one_hour["prediction_mw"]
    plt.figure(figsize=(8, 4.5))
    plt.hist(residual, bins=40, color=BLUE, alpha=0.85)
    plt.axvline(0, color=DARK, linewidth=1)
    plt.title("One-hour forecast residuals")
    plt.xlabel("Actual − forecast (MW)")
    plt.ylabel("Count")
    _save("residual_distribution.png")

    all_one_hour = demand_predictions[demand_predictions["horizon"] == "1 hour"].copy()
    local_target = all_one_hour["target_timestamp_utc"].dt.tz_convert(config["project"]["timezone"])
    all_one_hour["hour"] = local_target.dt.hour
    all_one_hour["absolute_error"] = (
        all_one_hour["target_demand_mw"] - all_one_hour["prediction_mw"]
    ).abs()
    error_hour = all_one_hour.groupby("hour")["absolute_error"].mean()
    plt.figure(figsize=(9, 4.5))
    plt.bar(error_hour.index, error_hour.values, color=ORANGE)
    plt.title("One-hour MAE by target hour")
    plt.xlabel("Pacific/Auckland hour")
    plt.ylabel("MAE (MW)")
    _save("error_by_hour.png")

    importance = pd.read_csv(PATHS.reports / "demand_feature_importance.csv")
    top = importance[importance["horizon"] == "1 hour"].nlargest(12, "importance").sort_values("importance")
    plt.figure(figsize=(8, 5.5))
    plt.barh(top["feature"], top["importance"], color=GREEN)
    plt.title("One-hour demand model permutation importance")
    plt.xlabel("Increase in MAE after permutation (MW)")
    _save("demand_feature_importance.png")

    spike = pd.read_csv(PATHS.processed / "spike_predictions.csv", parse_dates=["target_timestamp_utc"])
    plt.figure(figsize=(7, 5))
    PrecisionRecallDisplay.from_predictions(
        spike["is_spike"], spike["spike_probability"], color=ORANGE, name="Selected model"
    )
    plt.title("Price-spike precision–recall curve (holdout)")
    _save("spike_precision_recall.png")

    spike_metrics = json.loads((PATHS.reports / "spike_metrics.json").read_text())
    decision_cutoff = spike_metrics["decision_cutoff_selected_on_validation"]
    plt.figure(figsize=(5.5, 5))
    ConfusionMatrixDisplay.from_predictions(
        spike["is_spike"],
        spike["spike_probability"] >= decision_cutoff,
        display_labels=["No spike", "Spike"],
        cmap="Blues",
        colorbar=False,
    )
    plt.title(f"Price-spike confusion matrix ({decision_cutoff:.2f} validation cutoff)")
    _save("spike_confusion_matrix.png")

    fraction, mean_probability = calibration_curve(
        spike["is_spike"], spike["spike_probability"], n_bins=8, strategy="quantile"
    )
    plt.figure(figsize=(6, 5))
    plt.plot(mean_probability, fraction, marker="o", color=ORANGE, label="Model")
    plt.plot([0, 1], [0, 1], linestyle="--", color=DARK, label="Ideal")
    plt.title("Price-spike probability calibration")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed frequency")
    plt.legend(frameon=False)
    _save("spike_calibration.png")

    price_threshold = spike_metrics["spike_price_threshold_nzd_mwh"]
    plt.figure(figsize=(9, 4.5))
    clipped = aligned["price_nzd_mwh"].clip(upper=aligned["price_nzd_mwh"].quantile(0.995))
    plt.hist(clipped, bins=70, color=BLUE, alpha=0.85)
    percentile = spike_metrics["spike_percentile"] * 100
    plt.axvline(price_threshold, color=ORANGE, linestyle="--", label=f"Training {percentile:g}th percentile: ${price_threshold:,.0f}")
    plt.title("Wholesale price distribution (display clipped at 99.5th percentile)")
    plt.xlabel("NZD/MWh")
    plt.ylabel("Half-hour periods")
    plt.legend(frameon=False)
    _save("price_distribution.png")


if __name__ == "__main__":
    create_all_figures()
