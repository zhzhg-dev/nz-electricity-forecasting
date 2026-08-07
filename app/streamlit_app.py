"""Interactive historical demonstration for saved model outputs."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.features.build_features import add_target_calendar  # noqa: E402


st.set_page_config(page_title="NZ Electricity Intelligence", page_icon="⚡", layout="wide")
st.markdown(
    "<style>.block-container{padding-top:3.5rem;} div[data-testid='stMetricValue']{font-size:2rem;}</style>",
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    demand = pd.read_csv(ROOT / "data/processed/demand_predictions.csv", parse_dates=["target_timestamp_utc"])
    spike = pd.read_csv(ROOT / "data/processed/spike_predictions.csv", parse_dates=["target_timestamp_utc"])
    demo = pd.read_csv(ROOT / "data/processed/dashboard_data.csv", parse_dates=["timestamp_utc"])
    metrics = pd.read_csv(ROOT / "reports/demand_metrics.csv")
    importance = pd.read_csv(ROOT / "reports/demand_feature_importance.csv")
    return demand, spike, demo, metrics, importance


@st.cache_resource
def load_artifact(horizon: int) -> dict:
    return joblib.load(ROOT / f"models/demand_h{horizon}.joblib")


def local_sensitivity(row: pd.DataFrame, artifact: dict, top_features: list[str]) -> pd.DataFrame:
    """Approximate local drivers by replacing one value at a time with its training median."""
    base = float(artifact["model"].predict(row[artifact["features"]])[0])
    effects = []
    for feature in top_features:
        altered = row.copy()
        altered[feature] = artifact["feature_medians"][feature]
        counterfactual = float(artifact["model"].predict(altered[artifact["features"]])[0])
        effects.append({"feature": feature, "effect_mw": base - counterfactual})
    return pd.DataFrame(effects).sort_values("effect_mw", key=lambda values: values.abs())


config = load_config()
demand, spike, demo, metrics, importance = load_data()
timezone = config["project"]["timezone"]

st.title("⚡ NZ Electricity Intelligence")
st.caption("Historical machine-learning demonstration — not operational forecasts or market advice.")

selected_metrics = metrics[metrics["selected"].astype(str).str.lower().eq("true")]
one_hour_metrics = selected_metrics[selected_metrics["horizon"] == "1 hour"].iloc[0]
spike_summary = json.loads((ROOT / "reports/spike_metrics.json").read_text(encoding="utf-8"))
quality_summary = json.loads((ROOT / "reports/data_quality_report.json").read_text(encoding="utf-8"))

summary_cols = st.columns(4)
summary_cols[0].metric("Study region", "UNI zone")
summary_cols[1].metric("Market periods", f"{quality_summary['aligned']['rows']:,}")
summary_cols[2].metric("1-hour demand MAE", f"{one_hour_metrics['mae']:.1f} MW")
summary_cols[3].metric("Spike test PR-AUC", f"{spike_summary['test_metrics']['pr_auc']:.3f}")

st.divider()
st.subheader("Demand Forecast Explorer")
horizon_map = config["features"]["horizons"]
horizon_label = st.selectbox("Forecast horizon", list(horizon_map), index=1)
horizon = horizon_map[horizon_label]
available = demand[demand["horizon"] == horizon_label].sort_values("target_timestamp_utc")
local_labels = available["target_timestamp_utc"].dt.tz_convert(timezone)
default_idx = max(len(available) - 48, 0)
choice = st.selectbox(
    "Historical forecast period",
    options=range(len(available)),
    index=default_idx,
    format_func=lambda index: local_labels.iloc[index].strftime("%d %b %Y, %H:%M %Z"),
)
selected = available.iloc[choice]

cols = st.columns(4)
cols[0].metric("Expected demand", f"{selected['prediction_mw']:,.0f} MW")
cols[1].metric("Actual demand", f"{selected['target_demand_mw']:,.0f} MW")
cols[2].metric("90% empirical interval", f"{selected['lower_mw']:,.0f}–{selected['upper_mw']:,.0f} MW")
cols[3].metric("Absolute error", f"{abs(selected['target_demand_mw'] - selected['prediction_mw']):,.1f} MW")

window = available.iloc[max(choice - 96, 0) : min(choice + 49, len(available))]
forecast_figure = go.Figure()
forecast_figure.add_trace(go.Scatter(x=window["target_timestamp_utc"], y=window["upper_mw"], line=dict(width=0), showlegend=False))
forecast_figure.add_trace(
    go.Scatter(
        x=window["target_timestamp_utc"],
        y=window["lower_mw"],
        fill="tonexty",
        fillcolor="rgba(23,107,135,0.14)",
        line=dict(width=0),
        name="90% interval",
    )
)
forecast_figure.add_trace(go.Scatter(x=window["target_timestamp_utc"], y=window["target_demand_mw"], name="Actual", line=dict(color="#263238")))
forecast_figure.add_trace(go.Scatter(x=window["target_timestamp_utc"], y=window["prediction_mw"], name="Forecast", line=dict(color="#176B87")))
forecast_figure.update_layout(height=410, yaxis_title="Demand (MW)", xaxis_title="UTC", margin=dict(l=10, r=10, t=20, b=10))
st.plotly_chart(forecast_figure, use_container_width=True)

st.subheader("Price Spike Risk")
spike_match = spike[spike["target_timestamp_utc"] == selected["target_timestamp_utc"]]
if spike_match.empty:
    st.info("Price-spike risk is available for one-hour forecast periods in the final holdout.")
else:
    probability = float(spike_match.iloc[0]["spike_probability"])
    thresholds = config["app"]["risk_thresholds"]
    category = "HIGH" if probability >= thresholds["high"] else "MEDIUM" if probability >= thresholds["medium"] else "LOW"
    risk_cols = st.columns(3)
    risk_cols[0].metric("Risk category", category)
    risk_cols[1].metric("Spike probability", f"{probability:.1%}")
    risk_cols[2].metric("Spike definition", f"> NZ${spike_summary['spike_price_threshold_nzd_mwh']:,.0f}/MWh")
    st.progress(min(probability, 1.0))
    st.caption("LOW < 25%, MEDIUM 25–55%, HIGH ≥ 55%. The price threshold is the training-only 95th percentile.")

st.divider()
st.subheader("Model Explanation")
left, right = st.columns(2)
top = importance[importance["horizon"] == horizon_label].nlargest(10, "importance").sort_values("importance")
left.plotly_chart(
    px.bar(top, x="importance", y="feature", orientation="h", labels={"importance": "Permutation importance (MAE increase)", "feature": "Feature"}),
    use_container_width=True,
)
artifact = load_artifact(horizon)
origin_time = selected["target_timestamp_utc"] - pd.Timedelta(minutes=30 * horizon)
origin_row = demo[demo["timestamp_utc"] == origin_time]
if not origin_row.empty:
    explained_row = add_target_calendar(origin_row.iloc[[0]], horizon, timezone)
    sensitivity = local_sensitivity(explained_row, artifact, top["feature"].tail(8).tolist())
    sensitivity["direction"] = np.where(sensitivity["effect_mw"] >= 0, "raises forecast", "lowers forecast")
    right.plotly_chart(
        px.bar(sensitivity, x="effect_mw", y="feature", color="direction", orientation="h", color_discrete_map={"raises forecast": "#E07A5F", "lowers forecast": "#176B87"}),
        use_container_width=True,
    )
right.caption("One-feature sensitivity relative to its training median. This explains model behaviour; it is not causal inference.")

st.divider()
st.subheader("Historical Analysis")
demo["local_time"] = demo["timestamp_utc"].dt.tz_convert(timezone)
demo["hour"] = demo["local_time"].dt.hour + demo["local_time"].dt.minute / 60
demo["weekday"] = demo["local_time"].dt.day_name()
chart_choice = st.radio("View", ["Demand by hour", "Temperature vs demand", "Price distribution", "Price vs demand"], horizontal=True)
if chart_choice == "Demand by hour":
    chart = px.line(demo.groupby("hour", as_index=False)["demand_mw"].mean(), x="hour", y="demand_mw", labels={"demand_mw": "Average demand (MW)", "hour": "Local hour"})
elif chart_choice == "Temperature vs demand":
    chart = px.scatter(demo.sample(min(3000, len(demo)), random_state=42), x="temperature_2m", y="demand_mw", opacity=0.35, labels={"temperature_2m": "Temperature (°C)", "demand_mw": "Demand (MW)"})
elif chart_choice == "Price distribution":
    chart = px.histogram(demo, x="price_nzd_mwh", nbins=80, range_x=[0, demo["price_nzd_mwh"].quantile(0.995)], labels={"price_nzd_mwh": "Price (NZD/MWh)"})
else:
    chart = px.scatter(demo.sample(min(3000, len(demo)), random_state=42), x="demand_mw", y="price_nzd_mwh", opacity=0.35, labels={"demand_mw": "Demand (MW)", "price_nzd_mwh": "Price (NZD/MWh)"})
chart.update_layout(height=430, margin=dict(l=10, r=10, t=20, b=10))
st.plotly_chart(chart, use_container_width=True)

st.divider()
st.subheader("Model Performance")
display = metrics[["horizon", "model", "mae", "rmse", "smape_pct", "improvement_vs_baseline_pct"]].copy()
display.columns = ["Horizon", "Model", "MAE", "RMSE", "sMAPE (%)", "Improvement vs strongest baseline (%)"]
st.dataframe(display.round(2), use_container_width=True, hide_index=True)
st.caption("All metrics are from the untouched 1 July–31 December 2025 holdout. Model selection used earlier periods only.")

with st.expander("Method and limitations"):
    st.markdown(
        """
        - Demand and regional price data come from the New Zealand Electricity Authority EMI reports; Auckland weather comes from Open-Meteo.
        - Weather is observed historical weather, not archived operational weather forecasts.
        - The dashboard replays held-out historical predictions and is not connected to live dispatch systems.
        - A price spike is above the training-only 95th percentile. Spikes remained rare in the final holdout, so precision/recall are still sensitive to individual events.
        - Prediction intervals are empirical absolute-residual intervals, not conditional guarantees.
        """
    )
