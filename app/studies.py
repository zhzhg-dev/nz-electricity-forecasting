"""Small multiples and paired results for the field studies. Offline, no collector access."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.demand_replay import horizon_label
from app.interface import TEAL, OCHRE, SLATE, plot
from app import v4_view

DOCS = "https://github.com/zhzhg-dev/nz-electricity-forecasting/blob/main/docs/"


def chart(fig, axis):
    fig.update_layout(height=330, hovermode="x unified", margin=dict(l=2, r=12, t=52, b=0),
                      yaxis_title=axis, legend=dict(orientation="h", y=1.10, yanchor="bottom", x=0))
    plot(fig)


def table(frame, names):
    st.dataframe(frame[list(names)].rename(columns=names).round(2),
                 use_container_width=True, hide_index=True)


def winter(path):
    scores = pd.read_csv(path / "winter_2026.csv")
    st.title("Winter demand", anchor=False)
    st.write("On 7 August 2026 at 07:30 NZST, demand reached **2,400 MW**. The day-ahead blend "
             "missed it by 294 MW. The one-hour forecast was within 26 MW.")
    fig = go.Figure()
    for key, label, color in (("tree_mae", "Original tree", SLATE), ("blend_mae", "Blend", TEAL),
                              ("high_mae", "Blend at high load", OCHRE)):
        fig.add_bar(x=scores.horizon_hours.map(horizon_label), y=scores[key], name=label,
                    marker_color=color, texttemplate="%{y:.1f}", textposition="outside",
                    hovertemplate="%{y:.2f} MW<extra>%{fullData.name}</extra>", cliponaxis=False)
    fig.update_yaxes(range=[0, scores.high_mae.max() * 1.15])
    chart(fig, "Mean absolute error (MW)")
    st.caption("All 4,416 June–August targets per lead · 799 at or above 1,836 MW. "
               "Retrospective subset of the January–October replay, not a fresh holdout.")
    table(scores.assign(coverage_pct=scores.blend_coverage * 100),
          {"horizon_hours": "Lead (h)", "high_bias": "High-load bias (MW)",
           "peak_forecast_mw": "At peak (MW)", "coverage_pct": "Band coverage (%)",
           "blend_mean_width_mw": "Mean width (MW)"})
    st.write("Negative bias means underprediction. The 2027 test requires timestamped forecasts "
             "made before the issue boundary, plus all 92 days of labels.")


def weather(path):
    st.title("Temperature and forecast accuracy", anchor=False)
    left, right = st.columns(2)
    h = left.selectbox("Lead (hours)", [6, 24])
    lag = right.selectbox("Assumed run delay (hours)", [8, 12])
    data = pd.read_csv(path / "annual_weather.csv")
    part = data[(data.lag_hours == lag) & (data.horizon_hours == h)]
    year = part[part.period == "year"].set_index("weather")
    a, b = year.at["no_weather", "mae_mw"], year.at["auckland", "mae_mw"]
    st.write(f"Adding Auckland lowered error from **{a:.2f} to {b:.2f} MW** ({1 - b/a:.1%}) "
             f"on {int(year.test_n.iloc[0]):,} matched targets. With both stations: "
             f"**{year.at['auckland_whangarei', 'mae_mw']:.2f} MW**.")
    months = part[(part.weather == "auckland") & part.period.str.match(r"^20\d\d-")]
    fig = go.Figure(go.Bar(x=pd.to_datetime(months.period).dt.strftime("%b"),
                           y=months.delta_vs_no_weather_mw,
                           marker_color=[TEAL if d < 0 else OCHRE for d in months.delta_vs_no_weather_mw],
                           hovertemplate="%{y:+.2f} MW<extra></extra>"))
    chart(fig, "Change in MAE (MW)")
    st.caption("December 2025 – November 2026 · below zero favours weather. Monthly expanding fits. "
               "Arrival delays are assumptions, not measured timestamps.")
    st.write("The same gain did not consistently transfer to the frozen neural blend. "
             "This separate check uses an equal mix with the +8 h weather model.")
    bridge = pd.read_csv(path / "weather_bridge.csv")
    table(bridge[bridge.horizon_hours == h], {"split": "2026 window", "n": "Matched",
          "v3_mae_mw": "Blend (MW)", "v3_auckland_mae_mw": "Mix (MW)", "delta_vs_v3_mw": "Change (MW)"})


def nodes(path):
    data = json.loads((path / "nodal_study.json").read_text())
    st.title("Price spikes by node", anchor=False)
    left, right = st.columns(2)
    node = left.selectbox("Pricing node", ["All nodes", *data["by_node"]])
    season = right.selectbox("NZ season", ["Full year", "summer", "autumn", "winter", "spring"])
    if node == "All nodes":
        group = data["overall"] if season == "Full year" else data["by_season"][season]
    else:
        group = data["by_node"][node] if season == "Full year" else data["by_node_season"][node][season]
    labels = {"official_prss": "Official PRSS", "prss_margin": "PRSS minus threshold",
              "logistic": "Logistic regression", "hist_gradient_boosting": "Boosted trees"}
    results = pd.DataFrame.from_dict(group["models"], orient="index").rename(index=labels)
    st.write(f"**{group['paired']:,}** matched node periods out of {group['grid']:,}, with "
             f"**{group['known_onsets']:,}** observed event starts. Each method can send at most "
             "three alerts per node in a rolling week.")
    fig = go.Figure()
    for col, name, color in (("warned_onsets", "Starts warned", TEAL),
                             ("false_alerts", "False alerts", OCHRE)):
        fig.add_bar(x=results.index, y=results[col], marker_color=color, name=name)
    chart(fig, "Count")
    table(results.rename_axis("model").reset_index(), {"model": "Ranking", "ap": "Average precision",
          "alerts": "Alerts", "hits": "Hits", "false_alerts": "False alerts", "warned_onsets": "Starts warned"})
    st.caption("December 2025 – November 2026 · 1 h ahead. A hit during an ongoing spike need not "
               "warn of its start. The price threshold tracks the 95th percentile of 28 days of matured prices.")
    st.header("Annual price forecasts", anchor=False)
    st.caption("One-hour forecasts in NZD/MWh for the selected node. This table spans all seasons.")
    prices = pd.read_csv(path / "nodal_prices.csv")
    selected = "overall" if node == "All nodes" else node
    levels = prices[prices.node == selected].copy()
    levels["model"] = levels.model.map({"official_prss": "Official PRSS", "ridge_residual": "Ridge correction",
                                       "hgb_residual": "Boosted correction"})
    table(levels, {"slice": "Targets", "model": "Estimator", "n": "Matched",
                   "mae": "MAE", "rmse": "RMSE", "delta_mae": "MAE vs official"})
    st.markdown(f"[Price forecast protocol]({DOCS}nodal_prices.md)")


def deep(path):
    st.title("Sequence model comparison", anchor=False)
    data = pd.read_csv(path / "deep_study.csv")
    split = st.selectbox("Comparison", ["Nov 2026", "Jan–Oct 2026"])
    data = data[data.split == split]
    st.write("The compact PatchTST and TFT models each trailed the frozen blend at all four leads. "
             "Both were trained for six epochs with a single seed; this tests these configurations only.")
    fig = go.Figure()
    for key, name, color, dash in (("blend_mae", "Blend", TEAL, "solid"),
                                   ("patchtst_mae", "PatchTST", OCHRE, "dash"),
                                   ("tft_mae", "TFT", SLATE, "dot")):
        fig.add_scatter(x=data.horizon_hours.map(horizon_label), y=data[key], mode="lines+markers",
                        line=dict(color=color, width=3, dash=dash), name=name)
    chart(fig, "Mean absolute error (MW)")
    table(data, {"horizon_hours": "Lead (h)", "n": "Matched", "baseline_mae": "Ramp (MW)",
                 "blend_mae": "Blend (MW)", "patchtst_mae": "PatchTST (MW)", "tft_mae": "TFT (MW)"})
    st.caption("Both windows were already inspected before these challengers were tested.")


def delay(path):
    st.title("Delayed meter readings", anchor=False)
    h = st.selectbox("Forecast lead", [.5, 1., 6., 24.], index=2, format_func=horizon_label)
    data = pd.read_csv(path / "lag_study.csv")
    part = data[data.horizon_hours == h].sort_values("missing_slots")
    missing = part.iloc[1]
    st.write(f"With one missing reading the raw blend averaged **{missing.blend_mae:.2f} MW** absolute "
             f"error. Switching to the four-week seasonal median cut it to **{missing.served_mae:.2f} MW**.")
    fig = go.Figure()
    for key, name, color in (("blend_mae", "Unprotected blend", OCHRE),
                             ("served_mae", "With fallback", TEAL)):
        fig.add_bar(x=(part.missing_slots * 30).astype(str) + " min", y=part[key], name=name, marker_color=color)
    chart(fig, "Mean absolute error (MW)")
    st.caption("November 2026 stress test · simulated time missing from the tail of each input. "
               "The collector refuses more than seven missing trailing slots.")
    st.header("Historical drift", anchor=False)
    drift = pd.read_csv(path / "drift.csv")
    table(drift[drift.horizon_hours == h], {"month": "NZ month", "mae_mw": "MAE (MW)",
          "bias_mw": "Bias (MW)", "psi": "Load PSI", "mae_ratio": "Error ratio", "status": "Review"})
    st.caption("Original replay vs January–March 2026. Flags: load distribution index (PSI) ≥ 0.20 "
               "or MAE ≥ 1.25× reference. Seasonality alone can trigger a flag. No automatic retraining.")


def show_studies(root):
    panels = {"Winter peak": (winter, "operations"),
              "Delay-aware forecasts": (v4_view.delay, "v4"),
              "Chronos-2": (v4_view.sample, "v4_chronos"),
              "Peak warnings": (v4_view.events, "v4_events"),
              "Archived weather": (weather, "annual_weather"),
              "Three price nodes": (nodes, "nodal_study"), "Deep learning": (deep, "deep_study"),
              "Delay & drift": (delay, "lag_study")}
    if "study" not in st.session_state:
        query = st.query_params.get("study", "")
        st.session_state.study = next((name for name, (_, slug) in panels.items()
                                       if slug == query), "Winter peak")

    def sync_study():
        st.query_params.from_dict({"view": "studies", "study": panels[st.session_state.study][1]})

    selected = st.selectbox("Study", list(panels), key="study", on_change=sync_study)
    draw, file = panels[selected]
    draw(root / "reports")
    st.markdown(f"[Study method and limitations]({DOCS}{file}.md)"
                + (f"  /  [Forecast API]({DOCS}operations.md)" if file != "operations" else ""))
