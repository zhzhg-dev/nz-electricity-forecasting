"""Decision support desk with explicitly separated archived studies and on-demand data."""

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
from app.demand_replay import local_stamp, show_replay  # noqa: E402
from app.forward_view import show_forward, show_price_audit  # noqa: E402
from app import studies, v4_view  # noqa: E402
from app.interface import BAND, INK, OCHRE, SLATE, TEAL, plot  # noqa: E402
from app.navigation import shell  # noqa: E402


st.set_page_config(page_title="NZ Electricity | Outlook and risk", layout="wide")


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


def show_studies(root):
    """Separate URL routing from the panel renderers and preserve shareable scenario links."""
    panels = {"Winter peak": (studies.winter, "operations"),
              "Delay-aware forecasts": (v4_view.delay, "v4"),
              "Chronos-2": (v4_view.sample, "v4_chronos"),
              "Peak warnings": (v4_view.events, "v4_events"),
              "Archived weather": (studies.weather, "annual_weather"),
              "Three price nodes": (studies.nodes, "nodal_study"),
              "Deep learning": (studies.deep, "deep_study"),
              "Delay & drift": (studies.delay, "lag_study")}
    if "study" not in st.session_state:
        query = st.query_params.get("study", "")
        st.session_state.study = next((name for name, (_, slug) in panels.items()
                                       if slug == query), "Winter peak")

    def sync_study():
        st.query_params.from_dict({"view": "studies", "study": panels[st.session_state.study][1]})

    selected = st.selectbox("Study", list(panels), key="study", on_change=sync_study)
    draw, file = panels[selected]
    draw(root / "reports")
    st.markdown(f"[Study method and limitations]({studies.DOCS}{file}.md)"
                + (f"  /  [Forecast API]({studies.DOCS}operations.md)" if file != "operations" else ""))


view = shell()
if view in ("Warnings", "Exposure"):
    from app.decisions import show
    show(ROOT, view)
    st.stop()
if view in ("Outlook", "Network", "Weather", "Storage", "Service"):
    from app import desk, v5_network, v5_storage, v5_weather
    page = {"Outlook": desk.show, "Network": v5_network.show, "Weather": v5_weather.show,
            "Storage": v5_storage.show, "Service": desk.service}
    if view == "Service":
        from app.decisions import local_trial
        if local_trial():
            st.stop()
    page[view](ROOT)
    st.stop()
if view == "Field studies":
    show_studies(ROOT)
    st.stop()
if view == "Forecast comparison":
    show_forward(ROOT)
    public = "https://nz-electricity-forecasting.streamlit.app/"
    st.markdown(f"[Delayed readings]({public}?view=studies&study=v4)  /  "
                f"[Chronos-2 comparison]({public}?view=studies&study=v4_chronos)  /  "
                f"[Winter warnings]({public}?view=studies&study=v4_events)")
    st.stop()
if view == "Price alerts":
    show_price_audit(ROOT)
    st.stop()
if view == "Demand forecast replay":
    show_replay(ROOT)
    st.stop()
if view == "Regional model comparison":
    st.title("Regional demand models", anchor=False)
    st.caption("Upper North Island forecasts trained on one zone or on all five. "
               "Both approaches use only local history at forecast time.")
    scores = pd.read_csv(ROOT / "reports/regional_study.csv")
    windows = sorted(scores.start_nz.unique())
    start = st.selectbox("Evaluation period", windows, index=len(windows) - 1,
                         format_func=lambda date: "Jul–Dec 2024" if date == "2024-07-01" else "Jan–Jun 2025")
    fold = scores.loc[scores.start_nz.eq(start)].copy()
    fold["Estimator"] = (fold.panel.map({"UNI": "UNI", "five_zones": "Five zones"}) + " · "
                         + fold.model.map({"mlp": "Neural network", "histgb": "Boosted trees"}))
    table = fold.pivot(index="horizon_hours", columns="Estimator", values="mae_mw")
    chart = go.Figure()
    for name, color in (("Neural network", TEAL), ("Boosted trees", SLATE)):
        delta = table[f"Five zones · {name}"] - table[f"UNI · {name}"]
        chart.add_bar(name=name, marker_color=color, y=delta, text=delta.map("{:+.2f}".format),
                      x=["1 hour", "6 hours", "24 hours"], textposition="outside",
                      textfont_size=12, cliponaxis=False,
                      hovertemplate="%{text} MW<extra>%{fullData.name}</extra>")
    chart.update_layout(height=312, bargap=.48, bargroupgap=.09, margin=dict(l=0, r=10, t=66, b=6),
                        yaxis=dict(title="Change in MAE (MW)", zeroline=True),
                        legend=dict(orientation="h", y=1.14, yanchor="bottom"))
    plot(chart)
    st.write("Below zero, training on five zones reduced error. "
             "It helped the trees at 6 and 24 hours, but not the neural network.")
    st.header("Error by training region", anchor=False)
    st.caption(f"MAE in MW (lower is better). All four estimators were evaluated at the same "
               f"{int(fold.uni_scored_origins.iloc[0]):,} UNI issue times per horizon.")
    st.dataframe(table.rename_axis("Lead (hours)").round(2), use_container_width=True)
    st.caption("The local neural network had the lowest error at all three leads in both development "
               "periods. These results are separate from the 2026 holdout.")
    st.stop()

config = load_config()
demand, spike, demo, metrics, importance = load_data()
timezone = config["project"]["timezone"]

st.title("Market archive", anchor=False)
st.caption("Archived demand and price models use finalised market inputs at period start. "
           "Read their scores as retrospective comparisons.")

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
st.header("Demand history", anchor=False)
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
        fillcolor=BAND,
        line=dict(width=0),
        name="90% interval",
    )
)
forecast_figure.add_trace(go.Scatter(x=window["target_timestamp_utc"], y=window["target_demand_mw"], name="Actual", line=dict(color=INK)))
forecast_figure.add_trace(go.Scatter(x=window["target_timestamp_utc"], y=window["prediction_mw"], name="Forecast", line=dict(color=TEAL)))
forecast_figure.update_layout(height=410, yaxis_title="Demand (MW)", xaxis_title="UTC", margin=dict(l=10, r=10, t=20, b=10))
forecast_figure.update_layout(legend=dict(orientation="h", y=1.06, yanchor="bottom"))
plot(forecast_figure)

st.header("Price spike risk", anchor=False)
origin_time = selected["target_timestamp_utc"] - pd.Timedelta(minutes=30 * horizon)
spike_target = origin_time + pd.Timedelta(hours=1)
st.caption(f"Legacy reference time {local_stamp(origin_time)}. "
           f"The one-hour spike model targets {local_stamp(spike_target)}.")
spike_match = spike[spike["target_timestamp_utc"] == spike_target]
if spike_match.empty:
    st.info("The saved one-hour spike forecast is missing for this reference time.")
else:
    risk_score = float(spike_match.iloc[0]["spike_probability"])
    cutoff = spike_summary["decision_cutoff_selected_on_validation"]
    risk_cols = st.columns(3)
    risk_cols[0].metric("Alert decision", "Alert" if risk_score >= cutoff else "Below cutoff")
    risk_cols[1].metric("Model risk score", f"{risk_score:.3f}")
    risk_cols[2].metric("Spike definition", f"> NZ${spike_summary['spike_price_threshold_nzd_mwh']:,.0f}/MWh")
    cm = spike_summary["test_metrics"]["confusion_matrix"]
    st.caption(f"The evaluation triggers an alert at a score of {cutoff:.3f}. "
               f"Across the holdout it flagged {cm['tp']} true spike periods, "
               f"raised {cm['fp']} false alarms and missed {cm['fn']} spike periods. "
               "The class-weighted model produces an uncalibrated ranking score.")

st.markdown("[Official PRSS benchmark protocol](https://github.com/zhzhg-dev/nz-electricity-forecasting/blob/main/docs/prss_benchmark.md)")

st.divider()
st.header("Model drivers", anchor=False)
left, right = st.columns(2)
top = importance[importance["horizon"] == horizon_label].nlargest(10, "importance").sort_values("importance")
plot(
    px.bar(top, x="importance", y="feature", orientation="h", labels={"importance": "Permutation importance (MAE increase)", "feature": "Feature"}),
    area=left,
)
artifact = load_artifact(horizon)
origin_row = demo[demo["timestamp_utc"] == origin_time]
if not origin_row.empty:
    explained_row = add_target_calendar(origin_row.iloc[[0]], horizon, timezone)
    sensitivity = local_sensitivity(explained_row, artifact, top["feature"].tail(8).tolist())
    sensitivity["direction"] = np.where(sensitivity["effect_mw"] >= 0, "raises forecast", "lowers forecast")
    plot(
        px.bar(sensitivity, x="effect_mw", y="feature", color="direction", orientation="h", color_discrete_map={"raises forecast": OCHRE, "lowers forecast": TEAL}),
        area=right,
    )
    right.caption("One-feature sensitivity relative to its training median.")
else:
    right.info("Local sensitivity is available for dates covered by the archived feature sample "
               f"({local_stamp(demo['timestamp_utc'].min())} to {local_stamp(demo['timestamp_utc'].max())}).")

st.divider()
st.header("Market history", anchor=False)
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
plot(chart)

st.divider()
st.header("Forecast accuracy", anchor=False)
display = metrics[["horizon", "model", "mae", "rmse", "smape_pct", "improvement_vs_baseline_pct"]].copy()
display.columns = ["Horizon", "Model", "MAE", "RMSE", "sMAPE (%)", "Improvement vs strongest baseline (%)"]
st.dataframe(display.round(2), use_container_width=True, hide_index=True)
st.caption("These legacy results cover eligible periods in July–December 2025 under the original input-timing assumptions.")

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
