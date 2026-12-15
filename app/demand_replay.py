"""Historical demand forecasts and uncertainty diagnostics for the UNI market zone."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.interface import BAND, INK, SLATE, TEAL, plot


TZ = "Pacific/Auckland"
METHODS = {
    "fixed": "Fixed-width interval",
    "quantile": "Quantile interval",
    "calibrated": "Calibrated quantile interval",
}


@st.cache_data
def load_replay(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = pd.read_csv(
        root / "data/processed/demand_v2_predictions.csv.gz",
        parse_dates=["issue_utc", "target_start_utc", "target_end_utc"],
        dtype={"split": str},
    )
    metrics = pd.read_csv(root / "reports/demand_v2_metrics.csv", dtype={"split": str})
    return predictions.sort_values("target_start_utc"), metrics


def local_stamp(timestamp: pd.Timestamp) -> str:
    return timestamp.tz_convert(TZ).strftime("%d %b %Y, %H:%M %Z")


def horizon_label(hours: float) -> str:
    if hours < 1:
        return f"{hours * 60:g} minutes"
    return f"{hours:g} hour" if hours == 1 else f"{hours:g} hours"


def daily_chart(rows: pd.DataFrame, selected: pd.Series, *, comparison=False) -> go.Figure:
    # Keep elapsed time monotone on both daylight-saving transition days.
    frame = rows.set_index("target_start_utc").asfreq("30min")
    x = frame.index.tz_convert("UTC").tz_localize(None)
    local_labels = frame.index.tz_convert(TZ).strftime("%H:%M %Z")
    local = frame.index.tz_convert(TZ)
    tick = (local.minute == 0) & (local.hour % 4 == 0)
    fig = go.Figure()
    fig.add_scatter(x=x, y=frame["lower_mw"], mode="lines", line_width=0,
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=frame["upper_mw"], mode="lines", line_width=0,
                    fill="tonexty", fillcolor=BAND, legendrank=4,
                    name="90% interval", hoverinfo="skip")
    for column, label, color, dash in (
        ("actual_mw", "Observed", INK, "solid"),
        ("baseline_mw", "Tree" if comparison else "Baseline", SLATE, "dot"),
        ("prediction_mw", "Forecast", TEAL, "solid"),
    ):
        fig.add_scatter(
            x=x, y=frame[column], customdata=local_labels, name=label, mode="lines",
            legendrank={"prediction_mw": 1, "actual_mw": 2, "baseline_mw": 3}[column],
            line=dict(color=color, dash=dash, width=1.6 if dash == "dot" else 2.3),
            hovertemplate="%{customdata}   %{y:,.1f} MW<extra>%{fullData.name}</extra>",
        )
    cursor = selected["target_start_utc"].tz_convert("UTC").tz_localize(None)
    fig.add_vline(x=cursor, line_width=1, line_color="#8BA29E", line_dash="dash", layer="below")
    fig.add_scatter(
        x=[cursor],
        y=[selected["prediction_mw"]], mode="markers", marker=dict(
            size=11, color=TEAL, symbol="circle", line=dict(width=2, color="white")
        ), name="Selected forecast", showlegend=False, hoverinfo="skip",
    )
    fig.update_layout(
        height=318, margin=dict(l=0, r=10, t=6, b=0),
        xaxis=dict(tickmode="array",
                   tickvals=x[tick], ticktext=local[tick].strftime("%H:%M"), automargin=True),
        yaxis=dict(tickformat=",.0f", nticks=6, ticksuffix=" MW", showticksuffix="last"), hovermode="x",
        legend=dict(orientation="h", yanchor="bottom", y=1.06, x=0, font_size=12, traceorder="normal"),
        showlegend=True,
    )
    return fig


def show_replay(root: Path) -> None:
    st.title("Demand replay", anchor=False)
    st.caption("Upper North Island. The original tree model uses only completed half-hours.")
    predictions, metrics = load_replay(root)
    period_col, horizon_col = st.columns(2)
    periods = predictions["split"].drop_duplicates().tolist()
    split = period_col.selectbox("Evaluation period", periods, index=len(periods) - 1)
    if split == "2026":
        st.caption("January–October 2026 forward evaluation. Model weights, interval calibration "
                   "and the high-load threshold were fixed before this period.")
    period_rows = predictions.loc[predictions["split"].eq(split)]
    horizons = sorted(period_rows["horizon_hours"].unique().tolist())
    horizon = horizon_col.selectbox(
        "Forecast lead time", horizons, index=horizons.index(1) if 1 in horizons else 0,
        format_func=horizon_label,
    )
    forecasts = period_rows.loc[period_rows["horizon_hours"].eq(horizon)]
    scores = metrics.loc[metrics["split"].eq(split) & metrics["horizon_hours"].eq(horizon)]
    calibrated = scores.loc[scores["method"].eq("calibrated")].iloc[0]

    local_target = forecasts["target_start_utc"].dt.tz_convert(TZ)
    dates = local_target.dt.date.drop_duplicates().tolist()
    date_col, time_col = st.columns(2)
    # Prefer a complete local day when a split ends partway through a UTC day.
    day = date_col.selectbox("Target date (NZ)", dates, index=max(0, len(dates) - 2),
                             format_func=lambda d: d.strftime("%d %b %Y"))
    day_rows = forecasts.loc[local_target.dt.date.eq(day)].reset_index(drop=True)
    idx = time_col.selectbox(
        "Target period (NZ)", range(len(day_rows)), index=len(day_rows) // 2,
        format_func=lambda i: day_rows.at[i, "target_start_utc"].tz_convert(TZ).strftime("%H:%M %Z"),
    )
    record = day_rows.iloc[idx]
    st.write(
        f"**Issued** {local_stamp(record['issue_utc'])}　 "
        f"**Target** {local_stamp(record['target_start_utc'])} to "
        f"{local_stamp(record['target_end_utc'])}"
    )
    cols = st.columns(4)
    cols[0].metric("Forecast median", f"{record['prediction_mw']:,.0f} MW")
    cols[1].metric("Observed demand", f"{record['actual_mw']:,.0f} MW")
    cols[2].metric("90% interval", f"{record['lower_mw']:,.0f}–{record['upper_mw']:,.0f} MW")
    cols[3].metric("Seasonal baseline", f"{record['baseline_mw']:,.0f} MW")
    if record["baseline_fallback"]:
        st.caption("Missing history triggered the seasonal baseline's fallback for this period.")
    plot(daily_chart(day_rows, record))
    st.caption("Each point is a separate forecast issued at the selected lead time. The marker indicates the selected period.")

    st.header("Forecast accuracy", anchor=False)
    st.write(f"**{split}** · {horizon_label(horizon)} ahead · "
             f"{int(calibrated['observations']):,} scored periods of {int(calibrated['eligible']):,} eligible")
    cols = st.columns(3)
    cols[0].metric("Model MAE", f"{calibrated['mae_mw']:.2f} MW")
    cols[1].metric("Baseline MAE", f"{calibrated['baseline_mae_mw']:.2f} MW")
    cols[2].metric("High-load coverage", f"{calibrated['high_load_coverage']:.1%}"
                   if pd.notna(calibrated["high_load_coverage"]) else "No events")
    data = scores[["method", "coverage", "high_load_coverage", "predicted_high_load_coverage",
                   "mean_width_mw", "interval_score"]].copy()
    data["method"] = data["method"].map(METHODS)
    for col in ("coverage", "high_load_coverage", "predicted_high_load_coverage"):
        data[col] *= 100
    data.columns = ["Interval", "All (%)", "Observed high (%)", "Forecast high (%)",
                    "Mean width (MW)", "Interval score"]
    st.dataframe(data.round(2), use_container_width=True, hide_index=True)
    st.caption(
        f"High load starts at the training 95th percentile ({calibrated['high_cutoff_mw']:,.0f} MW). "
        f"Observed high uses the measured load "
        f"({int(calibrated['high_load_n']):,} periods). Forecast high uses the model median "
        f"({int(calibrated['predicted_high_load_n']):,} periods), available at issue time. "
        "A lower interval score rewards tighter bands and penalises missed observations."
    )
    with st.expander("Forecast timing and benchmark"):
        st.markdown(
            "Lead time runs from issue to the **start** of the target half hour. The replay assumes "
            "a completed period's demand becomes available at its end. The underlying historical "
            "data contain final values. Actual publication delays and revisions may change results.\n\n"
            "The seasonal comparison adds the mean demand change from matching half hours in the "
            "previous four weeks to the most recently completed load. It uses elapsed UTC weeks."
        )
