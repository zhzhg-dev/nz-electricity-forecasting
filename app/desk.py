"""The forecast desk computes each profile from a single eligible observation window."""
from contextlib import closing
from datetime import date
import json
import sqlite3

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.interface import TEAL, SLATE, OCHRE, BAND, INK, plot
from src.models.demand_v2 import ZONE, SLOT, boundary
from src.models.forward import history
from src.v5 import service as pilot
from src.v5.profile import request_window, PEAK

DOCS = "https://github.com/zhzhg-dev/nz-electricity-forecasting/blob/main/docs/"
STATUS = {"ready":"Complete through cutoff", "delayed":"Delayed data",
          "review":"Review required", "blocked":"Forecast withheld"}


@st.cache_data(show_spinner=False)
def archived(root):
    return history(root / "data/snapshots")


@st.cache_data(ttl=300, max_entries=1, show_spinner="Checking public demand readings…")
def readings():
    from src.v5.collector import fetch
    s, received, _, _ = fetch()
    return s, received


def local(t, fmt="%d %b, %H:%M %Z"):
    return pd.Timestamp(t).tz_convert(ZONE).strftime(fmt)


def half_hours(day):
    start = boundary(str(day))
    stop = boundary(str(day+pd.Timedelta(days=1)))
    return pd.date_range(start, stop, freq=SLOT, inclusive="left")


def input_panel(root):
    with st.container(key="deskinputs"):
        source, a, b, c = st.columns([1.4, 1.12, 1.1, 1.05])
        mode = source.selectbox("Data source", ["Historical replay", "Latest EMI readings"])
        if mode == "Historical replay":
            day = a.date_input("Issue date · NZ", date(2026,8,7), min_value=date(2026,1,1),
                               max_value=date(2026,11,29), format="DD/MM/YYYY")
            if not isinstance(day, date):
                return
            times = half_hours(day)
            slot = b.selectbox("Issue boundary", range(len(times)), index=3,
                               format_func=lambda i:local(times[i], "%H:%M %Z"))
            d = c.selectbox("Unavailable tail", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                            index=4, format_func=lambda n:f"{n*30} min")
            cutoff = times[slot]-pd.Timedelta(minutes=5)
            s = archived(root)
            loads = request_window(s, cutoff)
            loads.iloc[-d:] = np.nan
            return loads, cutoff, s
        a.caption("Upper North Island")
        b.caption("EMI · W_GD_C")
        c.button("Check again", help="Public readings are cached for up to five minutes.")
        try:
            series, received = readings()
        except (ValueError, OSError, KeyError, RuntimeError):
            st.error("EMI could not be verified. Try again or select historical replay.")
            return
        cutoff = pilot.now()
        if received > cutoff or cutoff-received > pd.Timedelta(minutes=6):
            st.error("Reading receipt is stale. Check again before using this view.")
            return
        st.caption(f"On-demand preview only. Source retrieved {local(received)}. "
                   "Not an issued forecast. Refresh to update.")
        return request_window(series, cutoff), cutoff, None


def chart(loads, frame, issue, truth):
    # An integer time axis retains BOTH 02:00 periods when Auckland falls back.
    ticks = np.arange(-24, 49, 8)
    x = np.arange(len(frame))
    fig = go.Figure()
    for name, fill in (("p95",None),("p05","tonexty")):
        fig.add_scatter(x=x, y=frame[name], line=dict(width=0), mode="lines",
                        fill=fill, fillcolor=BAND, name="90% band", showlegend=bool(fill),
                        legendrank=4, hoverinfo="skip")
    past = loads.iloc[-24:]
    fig.add_scatter(x=np.arange(-24,0), y=past, name="Observed", mode="lines", legendrank=1,
                    customdata=[local(t) for t in past.index], line=dict(color=INK,width=2.5),
                    hovertemplate="%{customdata}  ·  %{y:,.0f} MW<extra></extra>")
    labels = [local(t) for t in frame.index]
    fig.add_scatter(x=x,y=frame.p50, name="Forecast", mode="lines", legendrank=2,
                    line=dict(color=TEAL,width=3),
                    customdata=list(zip(labels, frame.p05, frame.p95, frame.risk)),
                    hovertemplate="%{customdata[0]}<br>Median %{y:,.0f} MW"
                                  "<br>90% band %{customdata[1]:,.0f}–%{customdata[2]:,.0f}"
                                  "<br>High load %{customdata[3]:.1%}<extra></extra>")
    if truth is not None:
        fig.add_scatter(x=x, y=truth.reindex(frame.index), mode="lines", name="Outcome",
                        legendrank=3, line=dict(color=OCHRE, dash="dot", width=2),
                        hovertemplate="Actual %{y:,.0f} MW<extra></extra>")
    tail = int((issue-loads.last_valid_index()-SLOT)/SLOT)
    fig.add_vrect(x0=-tail-.5, x1=-.5, fillcolor="#eee7dc", opacity=.58, line_width=0, layer="below")
    fig.add_vline(x=-.5, line_color=SLATE, line_width=1, line_dash="dot")
    peak = int(np.argmax(frame.p50.to_numpy()))
    fig.add_scatter(x=[peak],y=[frame.p50.iloc[peak]],mode="markers",hoverinfo="skip",
                    marker=dict(size=9,color=TEAL,line=dict(width=2,color="white")),showlegend=False)
    fig.update_layout(height=365, margin=dict(l=0,r=16,t=48,b=0), hovermode="x unified",
                      legend=dict(orientation="h",x=0,y=1.06,yanchor="bottom"),
                      xaxis=dict(tickvals=ticks, ticktext=[local(issue+k*SLOT,"%H:%M") for k in ticks],
                                 range=[-24.3,48.3]),
                      yaxis=dict(title="Mean load (MW)", tickformat=",.0f"))
    return fig


def show(root):
    st.title("Upper North Island outlook", anchor=False)
    inputs = input_panel(root)
    if inputs is None:
        return
    loads, cutoff, truth = inputs
    try:
        result = pilot.advisory(loads, cutoff)
    except (OSError, KeyError, ValueError):
        st.error("Outlook unavailable. Check the model files and the most recent usable reading.")
        return
    issue = pd.Timestamp(result["issue_utc"])
    status = result["status"]
    expired = truth is None and pilot.now() >= issue
    summary = (f"{STATUS[status]} · Last reading ended {local(result['last_end_utc'])}. "
               f"{result['planned_slots']} open period, {result['late_slots']} overdue, "
               f"{result['interior_gaps']} earlier gaps.")
    if expired:
        st.warning("The issue boundary passed during computation. Check again for the next run.")
        return
    if status == "blocked":
        st.warning(summary+" No forecast. Check the source before retrying.")
        return
    if status == "review":
        st.warning(summary+" Review only. Do not use as an operating forecast.")
    else:
        st.caption(("Simulated gap · " if truth is not None else "") + summary)
    frame = pd.DataFrame(result["forecasts"])
    frame.index = pd.DatetimeIndex(frame.target_start_utc)
    peak = frame.loc[frame.p50.idxmax()]
    with st.container(key="forecaststrip"):
        col, side = st.columns([3.4,1],gap="large")
        with side:
            st.html(f"""<aside class="peak-note">
                <span>Highest median</span>
                <strong>{peak.p50:,.0f} <small>MW</small></strong>
                <time>{local(peak.name)}</time>
                <dl><dt>90% interval at peak</dt><dd>{peak.p05:,.0f} – {peak.p95:,.0f} MW</dd>
                <dt>Chance of ≥{PEAK:,} MW</dt><dd>{peak.risk:.1%}</dd>
                <dt>Issue boundary</dt><dd>{local(issue)}</dd></dl></aside>""")
            compare = truth is not None and st.toggle("Reveal outcomes", value=True)
        with col:
            plot(chart(loads,frame,issue,truth if compare else None))
            st.caption(f"Half-hour starts in NZ time. Shading before the issue marks missing inputs. "
                       f"Information cutoff: {local(cutoff)}.")
    st.header("Forecast checks",anchor=False)
    table = frame.copy()
    table["NZ start"] = [local(t) for t in frame.index]
    table["Risk (%)"] = table.risk*100
    cols = ["NZ start", "p05","p50","p95","Risk (%)"]
    if "nhits_mw" in frame:
        cols.append("nhits_mw")
    if compare:
        table["Actual"] = truth.reindex(frame.index)
        cols.append("Actual")
    anchors = table.horizon_hours.isin([.5, 1., 6., 24.])
    st.dataframe(table.loc[anchors, cols].round(1).rename(columns={
        "p05":"P05", "p50":"Median", "p95":"P95", "nhits_mw":"N-HiTS"}),
        use_container_width=True, hide_index=True)
    if "nhits_mw" not in frame:
        st.caption("N-HiTS unavailable for this window. It supports up to seven missing trailing readings.")
    else:
        st.caption("N-HiTS is an independent point check, not the centre of the interval. "
                   "The original delay study scored 0, 1, 5 and 7 missing trailing readings.")
    out = table.assign(issue_utc=issue.isoformat(), cutoff_utc=cutoff.isoformat(),
                       last_end_utc=result["last_end_utc"], status=status,
                       mode="replay" if truth is not None else "preview", model=result["version"])
    st.download_button("Download half-hour profile", out.to_csv(index=False).encode(),
                       f"UNI-{issue:%Y%m%d-%H%M}Z.csv", mime="text/csv")
    with st.expander("Coverage and limitations"):
        st.write("The band describes individual half-hours, not the maximum of a whole day. "
                 "The weather study uses a different 6 h model. Neither preview is an official forecast.")
        audit = pd.read_csv(root/"reports/v5_profile.csv")
        rows = audit[(audit.version == result["version"]) & (audit.lead == 6)
                     & (audit.window == "Jan–Nov")]
        match = rows[rows["tail"] == result["tail_slots"]]
        if not match.empty:
            r = match.iloc[0]
            st.caption(f"Jan–Nov 2026 replay, 6 h with a {int(r['tail']*30)} min trailing gap: "
                       f"{r.coverage:.1%} coverage, {r.high_coverage:.1%} at high demand. "
                       "Other leads and gaps differ.")
        else:
            st.caption("No matched coverage audit for this delay and model version.")
        st.markdown(f"[Forecast method and release criteria]({DOCS}v5_product.md)")


def signal_stress(root):
    """Only fixed public replay metrics. Never open a trial ledger here."""
    table = pd.read_csv(root/"reports/nowcast_sensitivity.csv")
    st.header("When does a live signal help?", anchor=False)
    st.caption(f"Simulation on {table.n.iloc[0]:,} shared half-hours, January to November 2026. "
               "These are artificial signals, not measured Transpower results.")
    choices = {"Random error, 50 MW": "noise50", "Random error, 100 MW": "noise100",
               "Always 100 MW high": "bias100", "Perfect reading": "oracle"}
    scenario = st.selectbox("Simulated current reading", choices.keys())
    code = choices[scenario]
    column = code+"_mae_mw"
    delta = table[column]-table.p50_mae_mw
    fig = go.Figure(go.Bar(
        x=delta, y=table.gap_hours.astype(str)+" h", orientation="h", width=.47,
        text=[f"{v:+.2f}" for v in delta], textposition="outside", cliponaxis=False,
        textfont=dict(size=12, color=INK),
        marker_color=[TEAL if v < 0 else OCHRE for v in delta],
        customdata=table[["p50_mae_mw", column]],
        hovertemplate=("Gap: %{y}<br>Unchanged: %{customdata[0]:.2f} MW"
                       "<br>Adjusted: %{customdata[1]:.2f} MW<extra></extra>")))
    fig.update_xaxes(range=[-3.4, 3.4], zeroline=True, title="Change in six-hour MAE (MW)")
    fig.update_yaxes(autorange="reversed", title="Reading gap")
    fig.update_layout(height=264, margin=dict(l=0, r=15, t=4, b=0), showlegend=False)
    st.write("Left of zero reduces error. Right of zero increases it.")
    plot(fig)
    example = table[table.gap_hours == 9].iloc[0]
    st.write(f"With a nine-hour gap, the current half-hour estimate averages "
             f"**{example.prior_mae_mw:.2f} MW** of absolute error, compared with "
             f"**{example.seasonal_mae_mw:.2f} MW** for the four-week median. "
             f"Using the simulated signal changes six-hour error from "
             f"**{example.p50_mae_mw:.2f} to {example[column]:.2f} MW**.")
    st.caption("Random errors have zero mean; the stated MW value is their standard deviation. "
               "The simulation starts from the final reading, which is not available at issue.")
    st.markdown(f"[Method and limits]({DOCS}nowcast.md)")


def service(root):
    st.title("Service readiness", anchor=False)
    st.caption("Local pilot telemetry only. This page never requests or publishes a forecast.")
    now = pilot.now()
    if pilot.DATABASE.is_file():
        try:
            with closing(pilot.read_pilot()) as db:
                report = pilot.status(db, now)
                latest = pilot.latest(db, now)
        except (sqlite3.Error, ValueError, KeyError):
            st.error("Telemetry unavailable. Check the pilot database and the writer.")
            return
        state = report["state"]
        message = {"not_started":"No issues recorded", "no_current_forecast":"No current forecast"}
        st.header(message.get(state, STATUS.get(state,state)),anchor=False)
        for alert in report.get("alerts", []):
            st.warning(alert)
        st.write(f"Last 30 days: **{report.get('eligible',0)} of "
                 f"{report['scheduled']}** due forecasts eligible. "
                 f"Last 30 mature days: **{report.get('paired',0)} of {report.get('matured',0)}** "
                 "scheduled 6 h targets paired at D+7. Both windows start no earlier than the first attempt.")
        if latest:
            st.caption(f"Latest issue: {local(latest['issue_utc'])}. Expires "
                       f"{local(latest['expires_utc'])}. Refresh to recheck.")
        st.download_button("Download readiness report",json.dumps(report,indent=2),
                           "pilot-status.json",mime="application/json")
    else:
        st.header("No collector connected",anchor=False)
        st.write("The public workspace provides an on-demand preview. No persistent pilot ledger "
                 "is attached here, so uptime and realised accuracy are unknown.")
    st.header("Release decision · hold",anchor=False)
    st.write("No automatic switch. A 30-day operating record, 7-day label maturation, "
             "winter peak audit and operator approval are required. "
             "A comparable external UNI forecast has not been supplied.")
    st.markdown(f"[Start the pilot]({DOCS}v5_product.md)  /  "
                f"[Import an external benchmark]({DOCS}v5_benchmark.md)")
    st.header("Input delay stress test",anchor=False)
    st.caption("Historical replay, not operational telemetry. High load starts at 1,836 MW.")
    a,b = st.columns(2)
    h = a.selectbox("Forecast lead", [.5,1.,6.,24.], index=2,format_func=lambda v:f"{v:g} h")
    window = b.selectbox("2026 window", ["Jan–Nov","Winter"])
    m = pd.read_csv(root/"reports/v5_profile.csv")
    m = m[(m.lead == h) & (m.window == window)].sort_values("tail").copy()
    m["Use"] = np.where(m["tail"] >= 8, "Review only", "Pilot")
    m["Gap (min)"] = m["tail"]*30
    m["90% coverage (%)"] = m.coverage*100
    m["High load (%)"] = m.high_coverage*100
    m.rename(columns={"mae_mw":"MAE (MW)", "seasonal_mae":"Seasonal (MW)",
                      "high_bias_mw":"High bias (MW)"}, inplace=True)
    st.dataframe(m[["Gap (min)","Use","MAE (MW)","Seasonal (MW)","90% coverage (%)",
                    "High load (%)","High bias (MW)"]].round(2),hide_index=True,use_container_width=True)
    st.caption("High load (%) is interval coverage conditional on observed high demand. "
               "Negative bias means underprediction. Beyond 360 minutes the profile is withheld.")
    signal_stress(root)
