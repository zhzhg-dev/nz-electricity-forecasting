"""Matched forward comparisons using only published, offline artifacts."""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.demand_replay import TZ, daily_chart, horizon_label
from app.interface import INK, OCHRE, TEAL, SLATE, plot
from src.models.alert_audit import load_scored_month, top_k


@st.cache_data
def load_results(root: Path):
    cases = pd.read_csv(root / "data/processed/forward_predictions.csv.gz",
                        parse_dates=["issue_utc", "target_start_utc", "target_end_utc"])
    cases["local_start"] = cases.target_start_utc.dt.tz_convert(TZ)
    return (cases, pd.read_csv(root / "reports/forward_metrics.csv"),
            pd.read_csv(root / "reports/forward_monthly.csv"))


def calibration_chart(months):
    fig = go.Figure()
    dates = pd.to_datetime(months.month).dt.strftime("%b")
    for key, label, color, dash in (
        ("tree", "Original tree", OCHRE, "dot"),
        ("rolling", "Tree + rolling band", SLATE, "dash"),
        ("blend", "Neural blend + rolling band", TEAL, "solid"),
    ):
        fig.add_scatter(x=dates, y=months[key + "_coverage"], mode="lines+markers",
                        name=label, line=dict(color=color, width=2.5, dash=dash),
                        hovertemplate="%{y:.1%}<extra>%{fullData.name}</extra>")
    fig.add_hline(y=.90, line_color="#597486", opacity=.55, line_width=1)
    fig.update_layout(height=305, hovermode="x unified", margin=dict(l=0, r=16, t=64, b=6),
                      yaxis=dict(tickformat=".0%"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.12, x=0))
    return fig


def readout(row):
    """Values adjacent to the chart use the exact selected half-hour, not window averages."""
    issued = row.issue_utc.tz_convert(TZ)
    current = row.local_start
    fmt = "%H:%M %Z" if issued.date() == current.date() else "%d %b, %H:%M %Z"
    error = row.blend_mw - row.actual_mw
    return f"""
    <section class="readout" aria-label="Selected forecast" aria-live="polite">
      <div class="readout-heading">Forecast <time datetime="{current.isoformat()}">{current:%H:%M %Z}</time></div>
      <div class="readout-value">{row.blend_mw:,.1f} <small>MW</small></div>
      <dl>
        <div><dt>Observed</dt><dd>{row.actual_mw:,.1f} MW</dd></div>
        <div><dt>Forecast error</dt><dd>{error:+,.1f} MW</dd></div>
        <div><dt>90% interval</dt><dd>{row.blend_lower:,.0f}–{row.blend_upper:,.0f} MW</dd></div>
        <div><dt>Issued</dt><dd>{issued.strftime(fmt)}</dd></div>
      </dl>
      <div class="readout-foot">Historical replay, half-hour averages</div>
    </section>"""


def show_forward(root: Path):
    cases, results, monthly = load_results(root)
    with st.container(key="title"):
        title, download = st.columns([4, 1], vertical_alignment="center")
        title.title("Upper North Island demand", anchor=False)
    with st.container(key="filters"):
        a, b, c, d = st.columns(4)
        split = a.selectbox("Evaluation window", ["Nov 2026", "Jan–Oct 2026"])
        lead = b.selectbox("Forecast lead", [0.5, 1., 6., 24.], index=1, format_func=horizon_label)
        use = (cases.split == split) & (cases.horizon_hours == lead)
        dates = cases.loc[use, "local_start"].dt.date
        available = dates.drop_duplicates().tolist()
        day = c.selectbox("Target date", available, index=len(available) // 2,
                          format_func=lambda x: x.strftime("%a %d %b"))
        points = cases.loc[dates.index[dates == day]].reset_index(drop=True)
        idx = d.selectbox("Local time", range(len(points)), index=len(points) // 2,
                          format_func=lambda i: points.local_start.iloc[i].strftime("%H:%M %Z"))
    m = results.loc[(results.split == split) & (results.horizon_hours == lead)].iloc[0]
    export = cases.loc[use].drop(columns="local_start")
    download.download_button("Export CSV", export.to_csv(index=False),
                             file_name=f"uni-{split.replace(' ', '-')}-{lead:g}h.csv", mime="text/csv",
                             icon=":material/download:", on_click="ignore",
                             help=f"All {len(export):,} forecasts in this window at the selected lead")
    chart_data = points[["target_start_utc", "actual_mw", "tree_mw", "blend_mw", "blend_lower",
                         "blend_upper"]].rename(columns={"tree_mw": "baseline_mw",
                          "blend_mw": "prediction_mw", "blend_lower": "lower_mw", "blend_upper": "upper_mw"})
    row = points.iloc[idx]
    with st.container(key="profile"):
        graph, inspector = st.columns([2.65, 1], vertical_alignment="center")
        plot(daily_chart(chart_data, chart_data.iloc[idx], comparison=True), area=graph)
        inspector.html(readout(row))
    with st.container(key="score"):
        st.header("Model comparison", anchor=False)
        window = "Holdout" if split == "Nov 2026" else "Retrospective"
        st.caption(f"{window} sample: {int(m.n):,} matched half-hours in {split}. "
                   f"Mean absolute error fell by {m.tree_mae - m.blend_mae:.2f} MW "
                   f"({1 - m.blend_mae / m.tree_mae:.1%}) against the original tree.")
    rows = []
    for key, name in [("tree", "Original tree"), ("rolling", "Same tree + rolling band"),
                      ("blend", "Neural blend + rolling band")]:
        rows.append({"Forecast": name, "MAE (MW)": m.blend_mae if key == "blend" else m.tree_mae,
                     "Coverage (%)": m[key + "_coverage"] * 100,
                     "Mean width (MW)": m[key + "_mean_width_mw"], "Interval score": m[key + "_interval_score"]})
    st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, use_container_width=True)
    st.caption("Rolling bands use only completed outcomes from the preceding 28 days. "
               "A lower interval score rewards narrow bands and penalises misses.")
    st.write(f"Blend minus tree MAE: **{m.mae_delta:+.2f} MW**, with a seven-day block bootstrap "
             f"range of **{m.delta_lo:+.2f} to {m.delta_hi:+.2f} MW** (95%). "
             + ("The range includes zero; the direction is uncertain." if m.delta_lo <= 0 <= m.delta_hi
                else "Negative values favour the blend."))
    if not m.high_n:
        st.info(f"No periods reached the {m.high_cutoff_mw:,.0f} MW high-load threshold. "
                "This month cannot establish reliability at high load.")
    else:
        st.caption(f"At or above {m.high_cutoff_mw:,.0f} MW: {int(m.high_n):,} periods; "
                   f"original coverage {m.tree_high_coverage:.1%}, blend coverage {m.blend_high_coverage:.1%}.")
    st.header("Monthly coverage in 2026", anchor=False)
    st.caption(f"Both windows at {horizon_label(lead)} ahead. The horizontal line marks the 90% target.")
    plot(calibration_chart(monthly.loc[monthly.horizon_hours == lead]))
    with st.expander("Method and assumptions"):
        st.write(f"Forecasts combine {m.weight:.0%} neural and {1-m.weight:.0%} tree predictions. "
                 f"Neural-only MAE: {m.neural_mae:.2f} MW. Four-week baseline: {m.baseline_mae:.2f} MW. "
                 "The replay assumes demand is known as soon as each trading period ends.")
        st.write("Tree and neural weights were trained on completed targets through 2024. "
                 "The blend fraction was chosen on July–November 2025. Only the band scale adapts "
                 "to recent errors. November 2026 was kept separate from the previously examined months. "
                 "Resampling consecutive weeks retains short-range dependence, but a single month "
                 "contains only about four non-overlapping weeks.")
        st.markdown("[Read the evaluation protocol](https://github.com/zhzhg-dev/nz-electricity-forecasting/blob/main/docs/forward_protocol.md)")


@st.cache_data
def price_history():
    return load_scored_month()


def price_timeline(frame, model, budget, threshold):
    """Mark the actual target periods of one ranking, using the study's exact tie rule."""
    alert, _ = top_k(frame, model, budget)
    local = frame.target.dt.tz_convert(TZ)
    # Use an elapsed axis so both occurrences of 02:00 at the autumn clock change survive.
    elapsed = frame.target.dt.tz_convert("UTC").dt.tz_localize(None)
    labels = local.dt.strftime("%d %b, %H:%M %Z")
    ticks = (local.dt.hour == 0) & (local.dt.minute == 0) & (local.dt.day % 5 == 0)
    fig = go.Figure()
    hover = "%{customdata}<br>NZ$%{y:,.2f}/MWh<extra>%{fullData.name}</extra>"
    fig.add_scatter(x=elapsed, y=frame.final, customdata=labels, name="Final price",
                    mode="lines", line=dict(color=SLATE, width=1.2), hovertemplate=hover)
    fig.add_hline(y=threshold, line_color=INK, line_width=1, line_dash="dot")
    for hit, name, color in [(True, "Hit", TEAL), (False, "False alert", OCHRE)]:
        mask = alert & frame.final.gt(threshold).eq(hit)
        if mask.any():
            fig.add_scatter(x=elapsed[mask], y=frame.final[mask], customdata=labels[mask],
                            mode="markers", name=name, hovertemplate=hover,
                            marker=dict(color=color, size=8, symbol="circle" if hit else "x",
                                        line=dict(width=1, color="white")))
    fig.update_layout(height=296, margin=dict(l=0, r=18, t=50, b=0),
                      yaxis=dict(title="NZD/MWh", nticks=5),
                      xaxis=dict(tickmode="array", tickvals=elapsed[ticks],
                                 ticktext=local[ticks].dt.strftime("%d %b")),
                      legend=dict(orientation="h", y=1.09, yanchor="bottom"))
    return fig


def show_price_audit(root: Path):
    study = json.loads((root / "reports/alert_audit.json").read_text(encoding="utf-8"))
    original = json.loads((root / "reports/prss_2026_april.json").read_text(encoding="utf-8"))
    st.title("Ōtāhuhu price alerts", anchor=False)
    st.caption("April 2026 retrospective. Each model gets the same number of one-hour alerts, "
               "selected after the month ended.")
    with st.container(key="budget"):
        budget, ranking = st.columns(2)
        k = budget.radio("Alerts per model", [2, 12, 27], horizontal=True, index=2)
    names = {"official_prss_rank": "Official PRSS", "logistic": "Logistic regression",
             "hist_gradient_boosting": "Boosted trees"}
    choice = ranking.selectbox("Ranking on chart", list(names), format_func=names.get)
    frame, threshold = price_history()
    plot(price_timeline(frame, choice, k, threshold))
    st.caption(f"The dotted line marks NZ${threshold:.2f}/MWh. Each marker is a target period, "
               "not the time the alert was issued.")
    st.header("Early warnings", anchor=False)
    rows = [{"Ranking": names[r["model"]], "Average precision": round(original["models"][r["model"]]["ap"], 3),
             "Early warnings": r["events_warned_before_start"], "False alerts": r["false_alert_periods"],
             "True alert periods": r["true_alert_periods"]} for r in study["results"] if r["k"] == k]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.write("**101 event starts** can be verified. The first recorded period was already expensive, "
             "so its start is unknown. A correct alert issued after an event began is not an early warning.")
    st.caption("The threshold was the training 95th percentile. In April 834 of 1,440 "
               "periods exceeded it. The label no longer identifies rare extremes. Average precision uses "
               "the full ranking, so it does not change with the alert count.")
    st.markdown("[Study methods and full results](https://github.com/zhzhg-dev/nz-electricity-forecasting/blob/main/docs/alert_audit.md)")
