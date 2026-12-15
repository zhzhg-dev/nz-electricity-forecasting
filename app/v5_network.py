"""Six-hour network replay at a fixed local delivery day."""
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.interface import INK, SLATE, TEAL, plot

NAMES = {
    "TOTAL": "Five-zone sum", "NI": "North Island sum", "SI": "South Island sum",
    "UNI": "Upper North Island", "CNI": "Central North Island", "LNI": "Lower North Island",
    "USI": "Upper South Island", "LSI": "Lower South Island",
}
DOC = "https://github.com/zhzhg-dev/nz-electricity-forecasting/blob/main/docs/v5_hierarchy.md"


@st.cache_data(show_spinner=False)
def _read(path, modified):
    data = pd.read_csv(path, usecols=["target_start_utc", "delay_slots", "node",
                                     "actual_mw", "independent_mw", "mint_mw"])
    data["time"] = pd.to_datetime(data.pop("target_start_utc"), utc=True).dt.tz_convert("Pacific/Auckland")
    return data


def _curve(day):
    # Preserve physical order, including both occurrences of 02:00 on the 25-hour day.
    labels = day.time.dt.strftime("%H:%M %Z").tolist()
    ticks = [t for t in labels if t[:5] in ("00:00", "04:00", "08:00", "12:00", "16:00", "20:00")]
    fig = go.Figure()
    for key, name, colour, dash in (
        ("actual_mw", "Observed", INK, "solid"),
        ("independent_mw", "Independent", SLATE, "dash"),
        ("mint_mw", "Reconciled", TEAL, "solid"),
    ):
        fig.add_scatter(x=labels, y=day[key], name=name, mode="lines",
                        line=dict(color=colour, dash=dash, width=2.2),
                        hovertemplate="%{y:,.1f} MW<extra>%{fullData.name}</extra>")
    fig.update_layout(height=335, margin=dict(l=0, r=8, t=4, b=0), hovermode="x unified",
                      legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
                      xaxis=dict(type="category", tickvals=ticks, ticktext=[t[:5] for t in ticks]),
                      yaxis=dict(title="MW", tickformat=",.0f"))
    plot(fig)


def show(root):
    reports = root / "reports"
    path = reports / "v5_hierarchy_predictions.csv.gz"
    st.title("Regional demand", anchor=False)
    st.caption("Six-hour replay in New Zealand time. Island and total demand are sums of five EMI zones, "
               "not official island or national forecasts.")
    region, day, gap = st.columns([2, 1.25, 1.25])
    node = region.selectbox("Region", list(NAMES), format_func=NAMES.get, key="network_node")
    target = day.date_input("Delivery day", date(2026, 8, 7), min_value=date(2026, 1, 1),
                            max_value=date(2026, 11, 30), format="DD/MM/YYYY", key="network_day")
    delay = gap.selectbox("Input gap", [5, 1], format_func=lambda d: f"{30*d} minutes",
                          help="Simulated time from the last observed interval end to forecast issue.",
                          key="network_delay")
    data = _read(path, path.stat().st_mtime_ns)
    subset = data.loc[(data.delay_slots == delay) & (data.node == node)]
    curve = subset.loc[subset.time.dt.date == target].sort_values("time")
    if curve.empty:
        st.info("Select a delivery day between 1 January and 30 November 2026.")
        return
    _curve(curve)
    peak = curve.loc[curve.actual_mw.idxmax()]
    st.caption(f"Observed peak {peak.actual_mw:,.0f} MW at {peak.time:%H:%M %Z}. "
               f"At that half-hour the reconciled forecast was {peak.mint_mw:,.0f} MW. "
               "Each point was forecast six hours before delivery.")

    scores = pd.read_csv(reports / "v5_hierarchy.csv")
    table = scores.loc[scores.delay_slots == delay].set_index("node").loc[list(NAMES)]
    checks = pd.read_csv(reports / "v5_hierarchy_checks.csv").set_index("delay_slots").loc[delay]
    st.subheader("Network accuracy", anchor=False)
    st.caption(f"Mean absolute error in MW across {int(checks.n):,} half-hours, January–November 2026. "
               "Lower is better.")
    view = table[["independent_mae", "bottom_up_mae", "mint_mae"]].copy()
    view.columns = ["Independent", "Bottom-up", "Reconciled"]
    view.insert(0, "Region", view.index.map(NAMES))
    st.dataframe(view, hide_index=True, use_container_width=True,
                 column_config={col: st.column_config.NumberColumn(format="%.2f") for col in view.columns[1:]})
    total = table.loc["TOTAL"]
    st.write(f"Independent totals differed from their component forecasts by up to "
             f"{checks.independent_gap_mw:,.1f} MW. Bottom-up adds the zone forecasts. "
             "Reconciliation (MinT) adjusts all levels together. Both methods remove the mismatch.")
    st.caption(f"Five-zone error change with MinT versus bottom-up: {total.mint_minus_bu:+.2f} MW "
               f"(95% paired interval {total.vs_bu_lo:+.2f} to {total.vs_bu_hi:+.2f}). "
               "The interval includes zero, so neither method has a clear accuracy advantage. "
               f"[Method and source checks]({DOC})")
