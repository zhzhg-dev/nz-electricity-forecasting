"""Historical storage ledger, repriced with the same recorded actions."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.interface import INK, OCHRE, SLATE, TEAL, plot

SITES = {"OTA2201": "Ōtāhuhu", "HAY2201": "Haywards", "BEN2201": "Benmore"}
POLICIES = {"profile": "28-day profile", "prss": "One-hour PRSS",
            "risk": "Buffered PRSS", "fixed": "Fixed hours", "idle": "Idle"}
METHOD = "https://github.com/zhzhg-dev/nz-electricity-forecasting/blob/main/docs/v5_storage.md"


def show(root: Path):
    st.title("Battery dispatch", anchor=False)
    st.caption("Historical simulation · 1 Dec 2025 – 30 Nov 2026 · 1 MW / 2 MWh · "
               "95% efficiency each way · No live orders or actual earnings")
    left, right = st.columns(2)
    node = left.selectbox("Grid connection", list(SITES), format_func=lambda n: f"{SITES[n]} · {n}")
    wear = right.slider("Wear allowance (NZD per MWh exported)", 0, 50, 10, 5)
    daily = pd.read_csv(root/"reports/v5_storage_daily.csv", parse_dates=["date"])
    df = daily.loc[(daily.node == node) & daily.policy.isin(POLICIES)].copy()
    df["assumed_wear_nzd_per_mwh"] = wear
    df["wear_nzd"] = df.discharge_mwh * wear
    df["net_nzd"] = df.gross_nzd - df.wear_nzd
    net = df.pivot(index="date", columns="policy", values="net_nzd")
    margins = net.sum()
    losses = (net < -1e-8).sum()
    delta = margins.prss - margins.profile
    direction = "above" if delta >= 0 else "below"
    st.write(f"The one-hour price forecast (PRSS) finished **{abs(delta):,.0f} NZD {direction}** "
             f"the 28-day price profile. With a buffer for forecast errors, the battery lost "
             f"money on **{losses.risk} days** versus **{losses.prss}** without it.")
    fig = go.Figure()
    for policy, colour, dash in [
        ("profile", INK, "solid"), ("prss", TEAL, "solid"),
        ("risk", OCHRE, "dash"), ("fixed", SLATE, "dot"),
    ]:
        fig.add_scatter(
            x=net.index, y=net[policy].cumsum(), name=POLICIES[policy], mode="lines",
            line=dict(color=colour, width=2 if dash == "solid" else 1.7, dash=dash),
            hovertemplate=POLICIES[policy] + " · %{y:,.0f} NZD<extra></extra>",
        )
    fig.update_layout(
        height=355, margin=dict(l=0, r=12, t=12, b=0), hovermode="x unified",
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
        yaxis=dict(title="Cumulative margin (NZD)", tickformat=",.0f", zeroline=True),
        xaxis=dict(hoverformat="%d %b %Y", tickformat="%b\n%Y", nticks=7),
    )
    plot(fig)
    if wear == 10:
        summary = pd.read_csv(root/"reports/v5_storage.csv")
        r = summary.loc[(summary.node == node) & (summary.policy == "prss")].iloc[0]
        st.caption(f"PRSS minus profile · 95% paired block range: {r.lo_vs_profile:+,.0f} to "
                   f"{r.hi_vs_profile:+,.0f} NZD. The range includes zero, so the lead is uncertain.")
    st.caption("Changing wear reprices the same dispatch decisions made at 10 NZD/MWh. "
               "Margins exclude capital costs, fixed expenses, fees and taxes.")
    table = pd.DataFrame({
        "Strategy": pd.Series(POLICIES), "Export (MWh)": df.groupby("policy").discharge_mwh.sum(),
        "Gross (NZD)": df.groupby("policy").gross_nzd.sum(),
        "Net (NZD)": margins, "Loss days": losses, "Worst day (NZD)": net.min(),
    }).sort_values("Net (NZD)", ascending=False)
    st.dataframe(table.round(0).astype({c: int for c in table.columns[1:]}), hide_index=True,
                 use_container_width=True)
    st.caption(f"All {len(net)} NZ trading days included. In "
               f"{df.loc[df.policy == 'prss', 'missing_prss'].sum()} half-hours without an eligible "
               f"forecast, both PRSS strategies used the profile. [Method and assumptions]({METHOD})")
    st.download_button("Download daily ledger", df.to_csv(index=False, float_format="%.8f"),
                       f"{node}-wear-{wear}-daily.csv", "text/csv")
