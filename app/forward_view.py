"""Matched forward comparisons using only published, offline artifacts."""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.demand_replay import TZ, daily_chart, horizon_label, local_stamp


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
        ("tree", "Original tree", "#A6561D", "dot"),
        ("rolling", "Tree + rolling band", "#516A89", "dash"),
        ("blend", "Neural blend + rolling band", "#006C76", "solid"),
    ):
        fig.add_scatter(x=dates, y=months[key + "_coverage"], mode="lines+markers",
                        name=label, line=dict(color=color, width=2.5, dash=dash),
                        hovertemplate="%{y:.1%}<extra>%{fullData.name}</extra>")
    fig.add_hline(y=.90, line_color="#597486", opacity=.55, line_width=1)
    fig.update_layout(height=285, hovermode="x unified", margin=dict(l=0, r=16, t=8, b=6),
                      yaxis=dict(tickformat=".0%", title="Periods covered"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def show_forward(root: Path):
    cases, results, monthly = load_results(root)
    st.subheader("Upper North Island demand")
    a, b, c, d = st.columns(4)
    split = a.selectbox("Evaluation window", ["Nov 2026", "Jan–Oct 2026"])
    lead = b.selectbox("Forecast lead time", [0.5, 1., 6., 24.], index=1, format_func=horizon_label)
    use = (cases.split == split) & (cases.horizon_hours == lead)
    dates = cases.loc[use, "local_start"].dt.date
    available = dates.drop_duplicates().tolist()
    day = c.selectbox("Target day (NZ)", available, index=len(available) // 2,
                      format_func=lambda x: x.strftime("%a %d %b"))
    points = cases.loc[dates.index[dates == day]].reset_index(drop=True)
    idx = d.selectbox("Target start (NZ)", range(len(points)), index=len(points) // 2,
                      format_func=lambda i: points.local_start.iloc[i].strftime("%H:%M %Z"))
    m = results.loc[(results.split == split) & (results.horizon_hours == lead)].iloc[0]
    label = "New holdout" if split == "Nov 2026" else "Previously inspected period"
    st.write(f"**{label}:** across {int(m.n):,} matched forecasts, the blend averaged "
             f"**{m.blend_mae:.2f} MW** absolute error, versus **{m.tree_mae:.2f} MW** for the "
             f"original tree. Its 90% target band covered **{m.blend_coverage:.1%}** of observations.")
    chart_data = points[["target_start_utc", "actual_mw", "tree_mw", "blend_mw", "blend_lower",
                         "blend_upper"]].rename(columns={"tree_mw": "baseline_mw",
                          "blend_mw": "prediction_mw", "blend_lower": "lower_mw", "blend_upper": "upper_mw"})
    st.plotly_chart(daily_chart(chart_data, chart_data.iloc[idx], comparison=True),
                    use_container_width=True, config={"displayModeBar": False})
    row = points.iloc[idx]
    covered = row.blend_lower <= row.actual_mw <= row.blend_upper
    st.write(f"**Issued {local_stamp(row.issue_utc)}** for {local_stamp(row.target_start_utc)}. "
             f"Blend {row.blend_mw:,.1f} MW; observed {row.actual_mw:,.1f} MW "
             f"({'inside' if covered else 'outside'} the {row.blend_lower:,.1f}–{row.blend_upper:,.1f} MW band).")
    st.caption("The diamond marks the selected forecast. Each half-hour has a separate issue time. "
               "This replay assumes historical demand is available at period end; it is not a live forecast.")

    st.subheader("What changed the error and the uncertainty?")
    st.write(f"The blend uses {m.weight:.0%} neural predictions and {1-m.weight:.0%} tree predictions. "
             f"The neural model alone averaged **{m.neural_mae:.2f} MW** error, "
             f"and the four-week ramp baseline averaged **{m.baseline_mae:.2f} MW**.")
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
    st.subheader("Monthly coverage in 2026")
    st.caption(f"Both windows at {horizon_label(lead)} ahead. The horizontal line marks the 90% target.")
    st.plotly_chart(calibration_chart(monthly.loc[monthly.horizon_hours == lead]), use_container_width=True)
    with st.expander("How the comparison works"):
        st.write("Tree and neural weights were trained on completed targets through 2024. "
                 "The blend fraction was chosen on July–November 2025. Only the band scale adapts "
                 "to recent errors. November 2026 was kept separate from the previously examined months. "
                 "Resampling consecutive weeks retains short-range dependence, but a single month "
                 "contains only about four non-overlapping weeks.")
        st.markdown("[Read the evaluation protocol](https://github.com/zhzhg-dev/nz-electricity-forecasting/blob/main/docs/forward_protocol.md)")
    export = cases.loc[use].drop(columns="local_start")
    st.download_button("Download matched forecasts (CSV)", export.to_csv(index=False),
                       file_name=f"uni-{split.replace(' ', '-')}-{lead:g}h.csv", mime="text/csv")


def show_price_audit(root: Path):
    study = json.loads((root / "reports/alert_audit.json").read_text(encoding="utf-8"))
    original = json.loads((root / "reports/prss_2026_april.json").read_text(encoding="utf-8"))
    st.subheader("Ōtāhuhu price alerts")
    st.write("In April 2026, the official PRSS forecast ranked high-price periods best. "
             "Would it also have warned about more events if each model had the same number of alerts?")
    st.info("Retrospective ranking only. Picking a month’s highest scores requires the whole month. "
            "This is not a live alert policy.")
    k = st.radio("Alerts per model", [2, 12, 27], horizontal=True, index=2)
    names = {"official_prss_rank": "Official PRSS", "logistic": "Logistic regression",
             "hist_gradient_boosting": "Boosted trees"}
    rows = [{"Ranking": names[r["model"]], "Average precision": round(original["models"][r["model"]]["ap"], 3),
             "Early warnings": r["events_warned_before_start"], "False alerts": r["false_alert_periods"],
             "True alert periods": r["true_alert_periods"]} for r in study["results"] if r["k"] == k]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.write("**101 event starts** can be verified. The first recorded period was already expensive, "
             "so its start is unknown. A correct alert issued after an event began is not an early warning.")
    st.caption("The threshold was NZ$95.89/MWh, the training 95th percentile. In April 834 of 1,440 "
               "periods exceeded it. The label no longer identifies rare extremes. Average precision uses "
               "the full ranking, so it does not change with the alert count.")
    st.markdown("[Study methods and full results](https://github.com/zhzhg-dev/nz-electricity-forecasting/blob/main/docs/alert_audit.md)")
