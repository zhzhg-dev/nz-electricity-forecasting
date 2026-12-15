"""Small, offline evidence panels; never loads weights, receipts or an API."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.demand_replay import horizon_label
from app.interface import INK, OCHRE, SLATE, TEAL, plot


def render(fig, y_title):
    fig.update_layout(height=340, hovermode="x unified", margin=dict(l=2, r=12, t=56, b=0),
                      yaxis_title=y_title, legend=dict(orientation="h", y=1.09, yanchor="bottom"))
    plot(fig)


def table(data, cols):
    st.dataframe(data[list(cols)].rename(columns=cols).round(2), hide_index=True,
                 use_container_width=True)


def settings(labels):
    a, b = st.columns(2)
    h = a.selectbox("Forecast lead", [.5, 1., 6., 24.], index=2, format_func=horizon_label)
    return h, b.selectbox("Window", labels)


def delay(path):
    st.title("How late is the last reading?", anchor=False)
    h, window = settings(["Jan–Nov 2026", "Winter 2026", "Jan–Oct 2026", "Nov 2026"])
    def rows(file):
        df = pd.read_csv(path / file)
        return df[(df.horizon_hours == h) & (df.period == window)].sort_values("delay_slots")

    scores = rows("v4_metrics.csv")
    part = rows("v4_matched.csv")
    main = scores[scores.delay_slots == 5].iloc[0]
    st.write(f"With a 150 min delay, the seasonal fallback averaged **{main.policy_mw_mae:.2f} MW** "
             f"absolute error. The CatBoost median averaged **{main.p50_mae:.2f} MW** on the same "
             f"{main.n:,} targets. Paired change: {main.delta:+.2f} MW "
             f"(95% block interval {main.lo:+.2f} to {main.hi:+.2f}).")
    fig = go.Figure()
    for series, name, color, dash in (("policy_mw_mae", "Current rule", SLATE, "solid"),
                                      ("p50_mae", "CatBoost", TEAL, "solid"),
                                      ("gate_mae", "Gated mix", OCHRE, "dot")):
        fig.add_scatter(x=scores.delay_slots*30, y=scores[series], mode="lines+markers",
                        line=dict(color=color, width=2.5, dash=dash), name=name,
                        hovertemplate="%{y:.2f} MW<extra></extra>")
    fig.update_xaxes(dtick=30, title="Delay (minutes)")
    render(fig, "Mean absolute error (MW)")
    st.caption("Simulated delay · the current rule switches from the blend at 0 min to a "
               "seasonal median for missing readings. No live traffic is shown.")
    table(part.assign(minutes=part.delay_slots*30),
          {"minutes":"Delay (min)", "policy_mw":"Current", "tree_mw":"Tree", "p50":"CatBoost",
           "fixed":"Fixed mix", "gate":"Gated mix", "nhits_mw":"N-HiTS", "patchtst_mw":"PatchTST"})
    st.caption("Mean absolute error in MW · four delays shared by every model. "
               "Winter is a subset, not another test set.")
    st.header("Interval check · 150 min delay", anchor=False)
    high = (f" At loads ≥1,836 MW, coverage was {main.v4_high_coverage:.1%}."
            if main.high_n else " No targets reached 1,836 MW in this window.")
    st.write(f"The calibrated 90% interval covered **{main.v4_coverage:.1%}** of targets "
             f"and averaged {main.v4_width:.1f} MW wide.{high}")
    st.caption(f"Weighted interval score {main.wis:.2f} MW · Brier score {main.brier:.4f} "
               "for high load. Lower is better for both.")


def slice_by_delay(path, name):
    a, b = st.columns(2)
    h = a.selectbox("Forecast lead", [.5, 1., 6., 24.], index=2, format_func=horizon_label)
    delays = [0, 1, 5, 7] if name == "sample" else list(range(8))
    d = b.selectbox("Input delay", delays, index=delays.index(5), format_func=lambda n:f"{30*n} min")
    data = pd.read_csv(path/f"v4_{name}.csv")
    return data[(data.horizon_hours == h) & (data.delay_slots == d)].copy()


def sample(path):
    st.title("Chronos-2 on the same 176 issues", anchor=False)
    data = slice_by_delay(path, "sample")
    data = data[data.days == 14].set_index("variant").loc[["demand", "calendar", "calendar_weather"]]
    row = data.iloc[-1]
    st.write(f"With a 14-day history, adding the calendar and archived forecast weather "
             f"changed Chronos-2 error from **{data.chronos_mw.iloc[0]:.2f}** to "
             f"**{row.chronos_mw:.2f} MW**. N-HiTS scored **{row.nhits_mw:.2f} MW** on these issues.")
    data["inputs"] = ["Demand", "+ Calendar", "+ Weather"]
    labels = ["Current rule", "CatBoost", "N-HiTS", "Chronos-2", "+ Calendar", "+ Weather"]
    values = [row.policy_mw, row.p50, row.nhits_mw, *data.chronos_mw]
    fig = go.Figure(go.Bar(y=labels, x=values, orientation="h", marker_color=[SLATE, INK, INK]+[TEAL]*3,
                           texttemplate="%{x:.2f}", textposition="outside", showlegend=False,
                           hovertemplate="%{y} · %{x:.2f} MW<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, max(values)*1.2], title="Mean absolute error (MW)")
    render(fig, "")
    st.caption("Four fixed NZ dates and four local hours each month, January–November 2026. "
               "Weather assumes an eight-hour publication lag. Sample scores do not rank full runs.")
    table(data, {"inputs":"Chronos-2 inputs", "chronos_mw":"MAE", "chronos_wis":"WIS",
                 "delta_vs_cat":"MAE vs CatBoost", "lo":"95% low", "hi":"95% high"})
    st.caption("All scores in MW · differences below zero favour Chronos-2. "
               "Weighted interval score (WIS) measures all seven quantiles.")


def events(path):
    st.title("Warning at high demand", anchor=False)
    data = slice_by_delay(path, "events").set_index("rule").loc[
        ["policy", "v4_median", "risk_50", "risk_20"]]
    data["rule"] = ["Current rule", "CatBoost median", "Risk ≥50%", "Risk ≥20%"]
    a, b = data.iloc[-2], data.iloc[-1]
    st.write(f"Lowering the risk threshold from 50% to 20% flagged **{b.starts_caught}** "
             f"of {b.starts} high-load starts, up from **{a.starts_caught}**. "
             f"False alarms rose from **{a.fp}** to **{b.fp}** half-hours.")
    fig = go.Figure()
    for key, label, color in (("fn", "Missed high periods", TEAL), ("fp", "False alarms", OCHRE)):
        fig.add_bar(x=data.rule, y=data[key], name=label, marker_color=color,
                    hovertemplate="%{y} half-hours<extra></extra>")
    render(fig, "Half-hours")
    st.caption("June–August 2026 · 799 of 4,416 half-hours reached 1,836 MW. "
               "A start is caught if the first high half-hour is flagged; an ongoing alarm counts.")
    table(data, {"rule":"Rule", "starts_caught":"Starts caught", "starts_missed":"Starts missed",
                 "aligned_edges":"Exact new alarms", "alerts":"Flagged periods", "fp":"False alarms"})
    st.caption("These are retrospective thresholds, not dispatch instructions. "
               "An exact new alarm must also be off in the preceding period.")
