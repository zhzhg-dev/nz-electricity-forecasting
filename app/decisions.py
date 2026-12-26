"""V6 decision replays. The cloud UI reads fixed results, not training packages."""
import json
from pathlib import Path
import sqlite3

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.interface import INK, OCHRE, SLATE, TEAL, plot

DOCS = "https://github.com/zhzhg-dev/nz-electricity-forecasting/blob/main/docs/"
NAMES = {"weather":"With weather", "dynamic":"Dynamic mix", "equal":"Equal mix",
         "profile":"V5 profile", "v4":"V4 CatBoost", "dry":"Without weather",
         "nhits":"N-HiTS", "seasonal":"Seasonal"}
PERIODS = ["Jan–Nov 2026","Winter 2026"]


@st.cache_data(show_spinner=False, max_entries=4)
def read(path: Path, modified: int):
    frame = pd.read_csv(path, float_precision="round_trip")
    stamp = pd.to_datetime(frame.target_start_utc, utc=True).dt.tz_convert("Pacific/Auckland")
    frame["day"] = stamp.dt.date
    frame["clock"] = stamp.dt.strftime("%H:%M %Z")
    return frame


def layout(fig, units):
    fig.update_layout(height=325, margin=dict(l=0,r=14,t=68,b=0), hovermode="x unified",
                      legend=dict(orientation="h",x=0,y=1.04,yanchor="bottom"),
                      yaxis_title=units)
    return fig


def slice_period(f, period):
    if period == PERIODS[1]:
        return f[f.day.map(lambda t: t.month in (6,7,8))].copy()
    return f.copy()


def warnings_table(f, cutoff):
    rows = []
    for model in ("weather","dynamic","equal","profile","v4"):
        alert = f["risk_"+model] >= cutoff
        missed = int((~alert & f.high).sum())
        false = int((alert & ~f.high).sum())
        rows.append({"Model":NAMES[model], "Starts caught":f"{(f.start & alert).sum()} / {f.start.sum()}",
                     "False":false,"Missed":missed,"Alerts":int(alert.sum()),"4:1 loss":missed*4+false,
                     "Brier": round(((f["risk_"+model]-f.high.astype(float))**2).mean(),6)})
    return pd.DataFrame(rows)


def warning_trace(day, cutoff):
    fig = go.Figure()
    for key, color, dash in [("weather",SLATE,"dash"),("dynamic",TEAL,"solid")]:
        fig.add_scatter(x=day.clock, y=day["risk_"+key]*100, mode="lines", name=NAMES[key],
                        line=dict(color=color,dash=dash,width=2.4), hovertemplate="%{y:.1f}%")
    for caught, name, color, symbol in [(True,"Start caught",INK,"circle"),
                                        (False,"Start missed",OCHRE,"x")]:
        points = day[day.start & ((day.risk_dynamic>=cutoff)==caught)]
        if not points.empty:
            fig.add_scatter(x=points.clock, y=100*points.risk_dynamic, name=name, mode="markers",
                            marker=dict(size=11,color=color,symbol=symbol), customdata=points.actual_mw,
                            hovertemplate="%{customdata:,.0f} MW")
    fig.add_hline(y=100*cutoff,line=dict(color=OCHRE,width=1.3,dash="dot"))
    ticks = day.clock.iloc[::8]
    fig.update_xaxes(type="category", tickvals=ticks,ticktext=ticks.str[:5])
    fig.update_yaxes(range=[-3,104])
    return layout(fig,"High-load probability (%)")


def warning_panel(f, scores, controls):
    days = list(f.day.unique())
    default = f.loc[f.start & (f.risk_dynamic < .2), "day"].iloc[0]
    day = controls[1].selectbox("Inspect day · NZ", days, index=days.index(default),
                                format_func=lambda d:d.strftime("%d %b %Y"))
    level = controls[2].selectbox("Warn at", [10,20,30,50], index=1,format_func=lambda n:f"{n}%")
    cutoff = level/100
    frame = f[f.day==day]
    alert = frame.risk_dynamic >= cutoff
    starts = int(frame.start.sum())
    caught = f"{(alert & frame.start).sum()} / {starts}" if starts else "None"
    weight = f"{frame.w_weather.min():.0%}"
    if weight != f"{frame.w_weather.max():.0%}":
        weight += f" – {frame.w_weather.max():.0%}"
    with st.container(key="forecaststrip"):
        left, right = st.columns([3.4,1], gap="large")
        with left:
            plot(warning_trace(frame,cutoff))
            st.caption("Markers show the first half-hour at or above 1,836 MW. "
                       "The dotted line is your warning threshold. Times are local.")
        right.html(f"""<aside class="peak-note">
            <span>Dynamic mix · {day:%d %b}</span>
            <strong>{caught}</strong>
            <span>{"High-load starts caught" if starts else "No high-load starts"}</span>
            <dl><dt>False half-hour alerts</dt><dd>{(alert & ~frame.high).sum()}</dd>
            <dt>Missed high periods</dt><dd>{(~alert & frame.high).sum()}</dd>
            <dt>Weather weight</dt><dd>{weight}</dd>
            </dl></aside>""")
    st.header(f"{len(f):,} half-hours in this window", anchor=False)
    diff = (f.risk_dynamic >= cutoff) != (f.risk_weather >= cutoff)
    st.write(f"At {level}%, the dynamic mix and weather specialist differ on **{diff.sum():,}** "
             f"half-hours, including **{(diff & f.start).sum()}** episode starts.")
    st.dataframe(warnings_table(f,cutoff), use_container_width=True, hide_index=True)
    m = scores.loc["dynamic"]
    st.caption("Loss counts one unit per false warning and four per missed half-hour. "
               "Brier measures probability error, independent of the threshold. Lower is better.")
    st.write(f"Dynamic minus weather Brier: **{m.delta_brier:+.6f}** "
             f"(paired 95% block interval {m.brier_lo:+.6f} to {m.brier_hi:+.6f}). "
             "The replay does not justify replacing the weather reference.")
    f["dynamic_alert"] = f.risk_dynamic >= cutoff
    f["weather_alert"] = f.risk_weather >= cutoff
    f["cutoff_probability"] = cutoff
    with st.expander("Inspect changed decisions"):
        columns = ["day","clock","actual_mw","risk_weather","risk_dynamic","start"]
        st.dataframe(f.loc[diff,columns], hide_index=True,use_container_width=True)
        st.caption("The dynamic mix updates daily from 60 days of scores with a 7-day label delay. "
                   "The initial date on the chart illustrates a missed start at the fixed 20% rule. "
                   "Threshold changes are exploratory.")
    return f


def exposure_trace(f, scale):
    daily = f.groupby("day")[["weather_nzd","dry_nzd"]].sum()*scale
    delta = (daily.weather_nzd-daily.dry_nzd).cumsum()
    fig = go.Figure()
    fig.add_scatter(x=daily.index, y=delta, name="Cumulative difference", mode="lines",
                    line=dict(color=TEAL,width=2.5), fill="tozeroy",fillcolor="rgba(0,117,104,.08)",
                    customdata=daily.to_numpy(),
                    hovertemplate="Difference %{y:,.0f}<br>Weather %{customdata[0]:,.0f}"
                                  "<br>Without %{customdata[1]:,.0f}<extra></extra>")
    fig.add_hline(y=0,line=dict(color=SLATE,width=1))
    fig.update_xaxes(nticks=7,tickformat="%d %b")
    fig.update_yaxes(tickformat=",.0f")
    fig.update_layout(showlegend=False)
    return layout(fig,"Cumulative difference (NZ$)")


def sensitivity(f, scale):
    difference = (f.weather_nzd-f.dry_nzd)*scale
    daily = difference.groupby(f.day).sum()
    return dict(best=daily.idxmin(), without_day=daily.sum()-daily.min(),
                without_extremes=difference[~f.top_1pct].sum(),
                better=int((daily<0).sum()), days=len(daily))


def exposure_panel(f, scores, controls):
    share = controls[1].selectbox("Synthetic load share", [.1,.5,1.,2.,5.], index=2,
                                  format_func=lambda n:f"{n:g}%")
    ref = controls[2].selectbox("Inspect largest errors", ["weather","dry","nhits","profile","v4","seasonal"],
                                format_func=NAMES.get)
    wet, dry = scores.loc["weather"],scores.loc["dry"]
    delta = wet.delta_vs_dry_nzd*share
    st.caption("With weather minus without weather. Below zero means a smaller mismatch. "
               "The price is known only after the forecast.")
    with st.container(key="forecaststrip"):
        left,right = st.columns([3.4,1],gap="large")
        with left:
            plot(exposure_trace(f,share))
        right.html(f"""<aside class="peak-note">
            <span>Change in gross exposure</span>
            <strong>{delta/(dry.exposure_nzd*share):+.2%}</strong>
            <span>NZ$ {delta:+,.0f}</span>
            <dl><dt>With weather</dt><dd>NZ$ {wet.exposure_nzd*share:,.0f}</dd>
            <dt>Without weather</dt><dd>NZ$ {dry.exposure_nzd*share:,.0f}</dd>
            <dt>Matched half-hours</dt><dd>{int(wet.matched):,} / {int(wet.scheduled):,}</dd></dl>
            </aside>""")
    st.write(f"Paired 95% block interval for the difference: **NZD {wet.lo_nzd*share:+,.0f} "
             f"to {wet.hi_nzd*share:+,.0f}**. This is not a bill, profit or realised savings.")
    st.caption("Absolute MW error × 0.5 hours × load share × absolute Ōtāhuhu final price. "
               "Changing the share scales the proxy; it does not simulate an actual customer.")
    check = sensitivity(f,share)
    with st.expander("Does the result depend on one day?"):
        st.write(f"Weather reduced the proxy on {check['better']} of {check['days']} days. "
                 f"Removing its strongest day ({check['best']:%d %b}) leaves a difference "
                 f"of NZD {check['without_day']:+,.0f}. Separately, excluding all periods "
                 "ranked in the top 1% by absolute price across January–November leaves "
                 f"NZD {check['without_extremes']:+,.0f}. These are exploratory checks.")
    compare = pd.DataFrame({"Model":[NAMES[k] for k in scores.index],
                            "UNI MAE (MW)":scores.mae_mw.round(2),
                            "Mismatch (MWh)":(scores.abs_mwh*share).round(1),
                            "Gross exposure (NZ$)":(scores.exposure_nzd*share).round(),
                            "NZ$ / MWh served":scores.nzd_per_mwh.round(3)})
    st.dataframe(compare, use_container_width=True,hide_index=True)
    st.header(f"Largest contributions: {NAMES[ref]}",anchor=False)
    for k in scores.index:
        f[k+"_nzd"] *= share
    f["portfolio_share_pct"] = share
    field = ref+"_nzd"
    worst = f.nlargest(10,field)[["day","clock","actual_mw",ref+"_mw","price_nzd_mwh",field]]
    st.dataframe(worst.rename(columns={"day":"NZ date","clock":"Start","actual_mw":"Actual (MW)",
                 ref+"_mw":"Forecast (MW)","price_nzd_mwh":"NZ$ / MWh",field:"Exposure (NZ$)"}).round(2),
                 use_container_width=True, hide_index=True)
    return f


def show(root, view):
    warnings = view == "Warnings"
    study = "v6_mix" if warnings else "v6_exposure"
    st.title("High-load warnings" if warnings else "Price-weighted forecast error", anchor=False)
    st.caption("Historical UNI replay · Six hours ahead · 150 minutes of unavailable readings · "
               "Weather availability assumes an eight-hour release lag.")
    path = root/"reports"/f"{study}_predictions.csv.gz"
    if not path.exists() or not path.with_name(study+".csv").exists():
        st.error("This replay is unavailable. Restore both the summary and period ledger.")
        return
    frame = read(path, path.stat().st_mtime_ns)
    summary = pd.read_csv(path.with_name(study+".csv"))
    controls = st.columns(3)
    window = controls[0].selectbox("Evaluation window",PERIODS)
    f = slice_period(frame,window)
    scores = summary.loc[summary.period==window].set_index("model")
    body = warning_panel if warnings else exposure_panel
    data = body(f,scores,controls)
    st.download_button("Download selected window",data.to_csv(index=False).encode("utf8"),
                       f"UNI-{view.lower()}-{len(data)}.csv",mime="text/csv")
    st.markdown(f"[Methods, release assumptions and limits]({DOCS}{study}.md)")


def feed_panel(feed):
    ages = feed["reading_age_min"]
    if not feed["scheduled"]:
        return
    st.header("Delivery by New Zealand hour", anchor=False)
    hours = pd.DataFrame.from_dict(feed["by_nz_hour"], orient="index")
    fig = go.Figure()
    for key, name, color in [("eligible","Eligible",TEAL), ("review","Review",OCHRE),
                             ("blocked","Blocked",SLATE), ("failed","Failed",INK),
                             ("no_attempt","No attempt","#CAD3D8")]:
        fig.add_bar(x=hours.index.astype(int), y=hours[key], name=name, marker_color=color,
                    hovertemplate=name+": %{y}<extra></extra>")
    fig.update_layout(barmode="stack", height=275, margin=dict(l=0,r=0,t=72,b=0),
                      legend=dict(orientation="h",x=0,y=1.04,yanchor="bottom"), hovermode="x unified",
                      xaxis=dict(dtick=3, tickformat="02d", title="Issue hour (NZ local)"),
                      yaxis_title="Half-hours", yaxis_rangemode="tozero")
    plot(fig)
    if ages["n"]:
        st.write(f"Across {ages['n']:,} scheduled receipts, readings were **{ages['p50']:,.0f} min** "
                 f"old at the median and **{ages['p95']:,.0f} min** at the 95th percentile.")
    st.caption(f"Includes blocked readings. Retries recovered {feed['retry_recovered']} of "
               f"{feed['retried']} retried slots; {feed['retry_eligible']} became eligible.")
    with st.expander("Hourly counts and reading age"):
        table = hours[["scheduled","eligible","review","blocked","failed","no_attempt"]].copy()
        table.index.name = "NZ hour"
        table["Median age (min)"] = hours.reading_age_min.map(lambda dist: dist["p50"])
        st.dataframe(table, use_container_width=True)
    latest, prior = feed["last_48"], feed["previous_48"]
    st.subheader("Recent collection", anchor=False)
    st.write(f"Across the last {latest['scheduled']} due slots, **{latest['receipts']}** reports "
             f"arrived. **{latest['eligible']}** met the delivery rules. "
             f"{latest['no_attempt']} slots had no attempt and {latest['timeout_failed']} "
             "ended in a timeout.")
    if prior["scheduled"]:
        def summary(window):
            return {k:window[k] for k in ("scheduled","receipts","no_attempt","failed",
                    "timeout_failed","blocked","review","eligible","retry_recovered")}
        table = pd.DataFrame([summary(latest),summary(prior)], index=["Latest","Previous"])
        table.columns = ["Due","Reports","No attempt","Failed","Timeouts","Blocked",
                         "Review","Eligible","Recovered"]
        st.dataframe(table, use_container_width=True)
        st.caption("Up to 48 elapsed half-hours in each window. Timeouts are included in failures. "
                   "A report recovered by retry may still be too old to issue.")


def audit_panel(root, stamp):
    from src.v6 import now_audit
    st.header("Replay the original reports", anchor=False)
    st.caption("Retrospective only. Compare the closing half-hour model with a four-week "
               "median using only the readings available at each receipt. No forecast is issued.")
    if not st.button("Replay locked outcomes"):
        return
    try:
        result = now_audit.replay(root, stamp)
    except (OSError, ValueError, sqlite3.Error, KeyError):
        st.warning("Unable to verify the model or ledger. No records changed.")
        return
    st.write(f"**{result['paired']}** comparable slots from **{result['mature']}** elapsed "
             f"label deadlines across {result['dates']} NZ issue dates.")
    if result["paired"]:
        st.write(f"Mean absolute error: **{result['prior_mae_mw']:.2f} MW** for the model vs "
                 f"**{result['seasonal_mae_mw']:.2f} MW** for the four-week median.")
        rows = []
        for band, item in result["by_gap"].items():
            if not item["paired"]:
                continue
            rows.append({"Missing slots":band, "Pairs":item["paired"], "NZ dates":item["dates"],
                         "Model (MW)":item["prior_mae_mw"], "Median (MW)":item["seasonal_mae_mw"],
                         "Change (MW)":item["paired_delta_mw"]})
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, use_container_width=True)
        st.caption("Each missing slot is 30 minutes. Negative changes favour the model. "
                   "Adjacent slots share conditions; a single day is weak evidence.")
    else:
        st.caption("No usable pairs yet. Labels lock seven days after each half-hour ends.")
    if result["excluded"]:
        st.caption("Excluded: "+", ".join(f"{v} {k.replace('_', ' ')}" for k,v in result["excluded"].items()))
    st.download_button("Download retrospective comparison", json.dumps(result,indent=2),
                       "private-nowcast-audit.json", mime="application/json", on_click="ignore")


def current_panel(grid):
    latest = grid.get("latest") or {}
    item = latest.get("nowcast")
    if not item:
        return
    st.header("Closing half-hour", anchor=False)
    if item["state"] == "unavailable":
        st.caption("No current estimate for this window. Check the history and sensor timing.")
        return
    end = pd.Timestamp(latest["issue_utc"]).tz_convert("Pacific/Auckland")
    start = end-pd.Timedelta(minutes=30)
    st.write(f"Last estimate for **{start:%d %b %Y, %H:%M}–{end:%H:%M %Z}**: "
             f"**{item['prior_mw']:,.0f} MW** from delayed EMI history. This is not a meter reading.")
    if item["state"] == "warming_up":
        st.caption(f"Sensor calibration at this estimate: {item['train_n']} of {grid['min_pairs']} "
                   f"locked outcomes across {item['train_days']} of {grid['min_days']} NZ dates. "
                   "No sensor correction yet.")
    else:
        st.write(f"Calibrated estimate: **{item['augmented_mw']:,.0f} MW** with the signal, "
                 f"**{item['control_mw']:,.0f} MW** without.")
        if "augmented_6h_mw" in item:
            st.caption(f"Six-hour research comparison: {item['augmented_6h_mw']:,.0f} MW with "
                       f"the signal vs {item['control_6h_mw']:,.0f} MW without.")
    scores = grid["nowcast"]
    key = f"{item['model_id']}:{item['version']}"
    if key not in scores.get("by_version", {}):
        st.caption("Verification unavailable. Check the private signal history.")
        return
    stats = scores["by_version"][key]
    base = stats["baseline"]
    if base["paired"]:
        st.write(f"On {base['paired']} locked outcomes across {base['dates']} NZ dates, "
                 f"the history-only estimate has **{base['prior_mae_mw']:.2f} MW** MAE "
                 f"vs **{base['seasonal_mae_mw']:.2f} MW** for the four-week median.")
    else:
        st.caption("No verified error yet. Each reading locks seven days after the interval ends.")
    for name, results in [("Closing half-hour", stats["corrected"]),
                          ("Six hours ahead", scores["by_gap_version"].get(key+":"+latest.get("version",""), {}))]:
        if results.get("paired"):
            st.write(f"{name}: sensor minus control MAE **{results['paired_delta_mw']:+.2f} MW** "
                     f"on {results['paired']} pairs across {results['dates']} NZ dates.")


def sensor_evidence_panel(grid):
    """Show the operator what can be scored, not just the last successful fit."""
    result = grid.get("evidence")
    if not result or not result["recorded"]:
        return

    def local(value):
        if not value:
            return "—"
        return pd.Timestamp(value).tz_convert("Pacific/Auckland").strftime("%d %b %Y, %H:%M %Z")

    st.subheader("When can the signal be tested?", anchor=False)
    clocks = []
    for route, title in (("current", "Closing half-hour"), ("direct", "Direct +6 h")):
        groups = result["training"][route]
        for key, r in groups.items():
            name = title if len(groups) == 1 else f"{title} · {key.split(':')[0]} / {key.split(':')[1][:8]}"
            clocks.append({"Target": name, "Locked pairs": r["trainable"], "NZ dates": r["train_days"],
                           "Pending": r["pending"], "Missing": r["missing_label"],
                           "Next label lock": local(r["next_lock_utc"])})
            if r["ready"]:
                st.write(f"{name} has enough training data. A new prediction still needs a valid receipt.")
            elif r["earliest_ready_utc_from_existing"]:
                st.write(f"{name} could meet both requirements on "
                         f"**{local(r['earliest_ready_utc_from_existing'])}** if pending labels arrive.")
    if clocks:
        st.dataframe(pd.DataFrame(clocks), hide_index=True, use_container_width=True)
        st.caption(f"Each fit needs {grid['min_pairs']} locked pairs across at least {grid['min_days']} "
                   "NZ dates. A pending label cannot train a model. Passing both thresholds does not prove accuracy.")

    st.subheader("Same-window comparison", anchor=False)
    groups = result["by_version"]
    paired = sum(g["paired"] for g in groups.values())
    pending = sum(g["pending"] for g in groups.values())
    missing = sum(g["missing_label"] for g in groups.values())
    st.write(f"Both methods saved six-hour predictions in **{result['common']}** of "
             f"**{result['recorded']}** recorded windows. **{paired}** scored, "
             f"{pending} pending and {missing} without a locked reading.")
    labels = {"warming_up": "still training", "no_long_gap": "no long-gap match",
              "source_failed": "sensor failed", "direct_failed": "direct fit failed",
              "no_current": "no closing estimate"}
    if result["excluded"]:
        st.caption("Excluded: "+", ".join(f"{n} {labels[k]}" for k, n in result["excluded"].items()))
    if not paired:
        st.caption("No matched score yet. Both routes must predict before the same deadline.")
    for key, g in groups.items():
        if not g["paired"]:
            continue
        model, gap, current, prior = key.split(":")
        if len(groups) > 1:
            st.caption(f"{model} / {gap[:8]} · {current} / {prior[:8]}")
        mae = g["mae_mw"]
        st.write(f"On {g['paired']} shared outcomes across {g['dates']} NZ dates, the original "
                 f"long-gap forecast had **{mae['original']:.2f} MW** MAE.")
        table = []
        for name, title in (("direct_increment", "Direct"), ("transfer_increment", "Via closing estimate"),
                            ("transfer_vs_direct", "Via closing vs direct, both with sensor")):
            d = g["contrasts"][name]
            span = (f"{d['omit_date_min_mw']:+.2f} to {d['omit_date_max_mw']:+.2f}"
                    if g["dates"] > 1 else "—")
            table.append({"Change in MAE (MW)": title, "Per slot": d["delta_mw"],
                          "Per NZ date": d["equal_date_delta_mw"], "Omit one date": span})
        st.dataframe(pd.DataFrame(table).round(2), hide_index=True, use_container_width=True)
        st.caption("First two rows: with sensor minus without. Negative means lower error. "
                   "Each NZ date has equal weight in the date column. The last column drops one "
                   "date at a time; it is not a confidence interval.")
    st.download_button("Download paired evidence", json.dumps(result, indent=2, allow_nan=False),
                       "private-grid-evidence.json", mime="application/json", on_click="ignore")


def grid_panel(grid):
    """An observation and an issued forecast are different records."""
    if grid["mode"] == "off":
        return
    st.header("Transpower signal check", anchor=False)
    if grid["mode"] == "unavailable":
        st.warning("Check the private grid ledger and trial plan. Official scores are unaffected.")
        return
    latest = grid["latest"]
    sample = latest or grid["activation_probe"]
    if latest and latest["state"] == "source_failed":
        st.warning("Latest grid snapshot rejected. No earlier reading was carried forward.")
    elif sample:
        when = pd.Timestamp(sample["observed_utc"]).tz_convert("Pacific/Auckland")
        delay = (pd.Timestamp(sample["received_utc"])-when).total_seconds()/60
        kind = "Last scheduled observation" if latest else "Connection check only"
        st.write(f"{kind}: **{when:%d %b %Y, %H:%M %Z}**. Received {delay:.1f} minutes later.")
    st.caption(f"{grid['accepted']} accepted · {grid['failed']} failed · {grid['missed']} missed · "
               f"{grid['matched']} paired with the six-hour model. No effect on official delivery.")
    match = grid["last_match"]
    if match and match["state"] == "fit_failed":
        st.warning("The direct model failed. Its input was saved separately and is not a forecast.")
    elif not match or match["state"] == "warming_up":
        n = match["train_n"] if match else 0
        days = match["train_days"] if match else 0
        st.write(f"Training at last match: {n} of {grid['min_pairs']} verified pairs, "
                 f"covering {days} of {grid['min_days']} required NZ dates.")
    else:
        target = pd.Timestamp(match["target_start_utc"]).tz_convert("Pacific/Auckland")
        st.write(f"Last comparison for {target:%d %b %Y, %H:%M %Z}: "
                 f"**{match['augmented_mw']:,.0f} MW** with grid data, "
                 f"**{match['control_mw']:,.0f} MW** without.")
        st.dataframe(pd.DataFrame([{"Model": k.split(':')[-1][:10], **v}
                                   for k, v in grid["by_version"].items()]),
                     hide_index=True, use_container_width=True)
    st.caption("Northland and Auckland are separate inputs, not measured UNI demand. "
               "Only paired forecasts with locked outcomes enter the error comparison.")
    current_panel(grid)
    sensor_evidence_panel(grid)
    outage_sensor_panel(grid.get("outage_6h", {}))


def _band(hour):
    return f"{hour}:00–{int(hour)+5:02d}:59"


def daypart_panel(report):
    """Switch clocks explicitly: each table has a single denominator and time axis."""
    if not report:
        return
    if report.get("mode") == "unavailable":
        st.caption("Time bands unavailable. Check the primary ledger.")
        return
    if not report["by_issue"]["total"]["scheduled"]:
        return
    st.subheader("Coverage by time of day", anchor=False)
    view = st.radio("Group windows by", ["Target time", "Issue time"], horizontal=True,
                    key="trial_daypart_clock")
    rows = []
    if view == "Target time":
        section = report["by_target"]
        empty = [_band(h) for h, r in section["bands"].items() if r["matured"] and not r["paired"]]
        if not section["total"]["matured"]:
            st.caption("No mature targets yet. Switch to issue time to check collection.")
            return
        if empty:
            st.write("No verified forecasts for **"+", ".join(empty)+"** NZ time.")
        for h, r in section["bands"].items():
            rows.append({"NZ target": _band(h), "Paired / mature": f"{r['paired']} / {r['matured']}",
                         "Paired dates": r["paired_dates"],
                         "Model MAE": round(r["median_mae_mw"], 2) if r["paired"] else None,
                         "Seasonal MAE": round(r["seasonal_mae_mw"], 2) if r["paired"] else None,
                         "High load": r["high_n"] if r["paired"] else None})
        caption = ("All mature targets, six hours after issue. Errors in MW, calculated only on "
                   "paired forecasts. Blank cells mean no pairs, not zero error.")
    else:
        section = report["by_issue"]
        for h, r in section["bands"].items():
            rows.append({"NZ issue": _band(h), "Eligible / due": f"{r['eligible']} / {r['scheduled']}",
                         "Eligible": f"{r['eligible_fraction']:.1%}" if r["scheduled"] else None,
                         "Review": r["review"], "Blocked": r["blocked"],
                         "Failed": r["failed"], "Missed": r["no_attempt"]})
        caption = (f"Last {section['total']['scheduled']} elapsed windows. Failed requests, "
                   "missed windows and outdated readings stay in the denominator.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(caption)
    st.download_button("Download both time views", json.dumps(report, indent=2, allow_nan=False),
                       "private-time-bands.json", mime="application/json", on_click="ignore")


def outage_sensor_panel(result):
    if result.get("mode") == "unavailable":
        st.caption("Outage comparison unavailable. Check the grid and EMI ledgers together.")
        return
    if not result or not (result["recorded"] or result["withheld"]):
        return
    with st.expander("Six-hour forecasts during EMI outages"):
        st.write(f"**{result['recorded']}** cached baselines saved before issue. "
                 f"**{result['predicted']}** also have both corrections. "
                 f"**{result['paired']}** comparisons have a verified outcome.")
        st.caption(f"{result['warming_up']} baseline only during warm-up. "
                   f"{sum(result['withheld'].values())} withheld. "
                   f"{result['pending']} awaiting lock. {result['missing_label']} missing at lock. "
                   "Recorded research only. No delivery credit or backfill.")
        for key, group in result["by_version"].items():
            records = []
            for h, band in group["by_target"].items():
                if not band["recorded"]:
                    continue
                errors = band.get("paired_mae_mw", {})
                records.append({"NZ target": _band(h), "Saved": band["recorded"],
                                "Paired": band["paired"], "Dates": band["dates"],
                                "Without grid": errors.get("control_mw"),
                                "With grid": errors.get("augmented_mw"), "Change": band.get("delta_mw")})
            st.dataframe(pd.DataFrame(records).round(2), hide_index=True, use_container_width=True)
            st.caption(f"Models {key.split(':')[1][:8]} / {key.split(':')[-1][:8]}. "
                       "MAE in MW on the same target intervals. Negative change favours the grid input.")
        st.download_button("Download outage comparison", json.dumps(result, indent=2, allow_nan=False),
                           "private-outage-sensor.json", mime="application/json", on_click="ignore")


def outage_panel(result):
    """Keep failed requests separate from fresh receipts carrying old observations."""
    if result.get("mode") != "diagnostic_only":
        return
    transport = result["transport"]
    streak = transport["consecutive_source_failures"]
    preview = result["preview"]
    if not streak and preview["state"] not in ("available", "withheld"):
        return

    def local(value):
        return pd.Timestamp(value).tz_convert("Pacific/Auckland")

    if streak:
        msg = f"EMI requests failed in {streak} consecutive completed windows."
        if preview["state"] == "recovered":
            st.info(msg+" A newer report has arrived. Its readings may still be stale.")
        else:
            st.warning(msg+" Historical predictions have not been reissued.")
    if result["reduced_retries"]:
        st.caption("Reduced retries: the next window still opens on time. One full request, "
                   "then at most one retry after two minutes.")
    if preview["state"] == "available":
        start, end = local(preview["target_start_utc"]), local(preview["target_end_utc"])
        st.subheader("Cached estimate · not issued", anchor=False)
        st.write(f"**{start:%d %b %Y, %H:%M}–{end:%H:%M %Z}** · "
                 f"**{preview['p50']:,.0f} MW** · P05–P95: {preview['p05']:,.0f}–{preview['p95']:,.0f} MW · "
                 f"{preview['tail_slots']/2:g} h gap")
        st.caption(f"Four-week median: {preview['seasonal_mw']:,.0f} MW. "
                   f"Calculated at {local(preview['as_of_utc']):%H:%M %Z} for a target six hours "
                   f"after {local(preview['reference_utc']):%H:%M %Z}. Last reading ended "
                   f"{local(preview['last_end_utc']):%d %b, %H:%M %Z}. Research only. "
                   "Not a current reading, alert or delivery. Refresh to check again.")
    elif preview["state"] == "withheld":
        st.caption("No cached estimate. A verified full report within 12 hours, a 4–18 hour "
                   "reading gap and sufficient history are required.")


def transport_panel(result):
    if result.get("mode") != "diagnostic_only":
        return
    audit = result["transport"]
    if not audit["attempts"]:
        return
    with st.expander("Request timing and recovery"):
        st.write(f"**{audit['attempts']}** attempts in {audit['scheduled']} elapsed windows. "
                 f"{audit['timeout_attempts']} timed out. Retries recovered "
                 f"{audit['retry_recovered']} reports.")
        rows = []
        for r in audit["by_route"]:
            ms = r["elapsed_p50_ms"]
            rows.append({"Try": r["attempt"], "EMI route": r["route"].title(), "Days": r["days"],
                         "Attempts": r["attempts"], "Reports": r["receipts"],
                         "Timeouts": r["timeout_attempts"],
                         "Median (s)": round(ms/1000, 2) if ms is not None else None})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        if audit["failure_types"]:
            st.caption("Failures by attempt: "+", ".join(
                f"{n} {name.replace('_',' ')}" for name, n in audit["failure_types"].items()))
        st.caption(f"{audit['unlogged_attempts']} attempts without verified timing metadata. "
                   "Median duration includes failed attempts. Both routes use the same source.")
        st.download_button("Download request diagnostics", json.dumps(audit, indent=2),
                           "private-request-health.json", mime="application/json", on_click="ignore")


def gap_evidence_panel(evidence):
    """Keep the local label clock visible even before a first error can be measured."""
    for version, group in evidence["by_version"].items():
        overall = group["total"]
        if len(evidence["by_version"]) > 1:
            st.write(f"Model {version[:10]}")
        if not overall["paired"]:
            st.write(f"**{overall['recorded']} recorded**, no verified pairs yet.")
        else:
            st.write(f"**{overall['paired']} paired** across {overall['paired_dates']} NZ target dates. "
                     f"The 90% interval covered {overall['covered']} of {overall['paired']} targets.")
        rows = []
        for hour, r in group["by_target_hour_nz"].items():
            lock = r["next_lock_nz"]
            row = {"NZ target": _band(hour), "Recorded": r["recorded"], "Waiting": r["pending"],
                   "Paired": r["paired"], "No label": r["missing_locked_label"]}
            if overall["paired"]:
                contrast = r.get("model_minus_seasonal", {})
                row.update({"Dates": r["paired_dates"],
                            "Model MAE": round(r["mae_mw"], 2) if r["paired"] else None,
                            "Seasonal MAE": round(r["seasonal_mae_mw"], 2) if r["paired"] else None,
                            "Δ per date": round(contrast["equal_date_delta_mw"], 2) if contrast else None})
            if overall["pending"]:
                row["Next lock (NZ)"] = pd.Timestamp(lock).strftime("%d %b %Y %H:%M") if lock else None
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("Targets use NZ start times. Each label locks seven days after the half-hour ends. "
                   "No label means the deadline passed without a usable reading.")
        if overall["paired"]:
            st.caption("MAE in MW uses matching half-hours. Δ per date gives each target date equal "
                       "weight; negative favours the model. Blank errors mean no pairs.")


def local_trial():
    """Only expose the extra panel on the private operator's host."""
    from src.v6 import trial
    if not (trial.ROOT/"plan.json").is_file():
        return
    if st.toggle("View original V5 ledger",value=False):
        return False
    st.title("30-day field trial",anchor=False)
    try:
        result = trial.status(trial.ROOT, hourly=True)
    except (OSError, ValueError, KeyError, sqlite3.Error):
        st.error("Trial data unavailable. Verify the private state directory.")
        return True

    def local(key):
        stamp = result.get(key)
        if not stamp:
            return "Not received"
        return pd.Timestamp(stamp).tz_convert("Pacific/Auckland").strftime("%d %b %Y, %H:%M %Z")

    d = result["delivery"]
    active = "Collector active" if result["writer_active"] else "Collector inactive"
    phase = {"field":"Issuance", "follow_up":"Outcome collection", "finished":"Ended"}[result["phase"]]
    st.caption(f"{active} · {phase} · Private local ledger · Release on hold")
    left,right = st.columns(2)
    left.metric("Latest receipt",local("last_receipt_utc"))
    right.metric("Last reading ended",local("last_reading_end_utc"))
    outage_panel(result.get("outage", {}))
    age = result["reading_age_minutes"]
    if age is not None:
        note = f"At this check the last completed reading was {age:,.0f} minutes old."
        if age > 360:
            st.warning(note+" No new profile is possible without fresher readings.")
        else:
            st.caption(note+" Usability is assessed at each issue boundary.")
    st.header(f"{d['scheduled']:,} of {result['planned']:,} boundaries due",anchor=False)
    st.progress(d["scheduled"]/result["planned"])
    st.write(f"**{d['eligible']:,}** eligible · **{d['review']:,}** in review · "
             f"**{d['undelivered']:,}** undelivered · **{d['no_attempt']:,}** without an attempt")
    if result.get("last_attempt"):
        a = result["last_attempt"]
        st.caption(f"Latest attempt: {a['state']} ({a['reason'].replace('_',' ')}).")
    st.caption(f"First issue {local('first_issue_utc')}. Last issue {local('last_issue_utc')}. "
               f"Final label lock {local('lock_utc')}. No forecasts are backfilled.")
    feed_panel(result["feed"])
    transport_panel(result.get("outage", {}))
    st.header("Six-hour verification",anchor=False)
    st.write(f"{result['paired']} paired out of {result['matured']} mature six-hour outcomes. "
             "Only outcomes received by seven days after target end are used.")
    if result.get("by_version"):
        st.dataframe(pd.DataFrame(result["by_version"]),hide_index=True,use_container_width=True)
    daypart_panel(result.get("dayparts"))
    st.header("Long-gap research estimates", anchor=False)
    side = result["long_gap"]
    st.caption("Six-hour estimates recorded before each deadline. Excluded from delivery "
               "and primary scores. Historical replays never enter this ledger.")
    if side["mode"] == "unavailable":
        st.warning("Research ledger unavailable. Check the local long-gap file.")
    elif side["latest"]:
        latest = side["latest"]
        target = pd.Timestamp(latest["target_start_utc"]).tz_convert("Pacific/Auckland")
        issued = pd.Timestamp(latest["issue_utc"]).tz_convert("Pacific/Auckland")
        st.write(f"Last recorded for **{target:%d %b %Y, %H:%M %Z}**: "
                 f"**{latest['p50']:,.0f} MW** (P05–P95: {latest['p05']:,.0f}–{latest['p95']:,.0f} MW).")
        st.caption(f"Issue: {issued:%d %b %H:%M %Z}. Reading gap: {latest['tail_slots']/2:g} hours.")
        gap_evidence_panel(side["evidence"])
    else:
        st.caption("Waiting for a scheduled receipt with a 4–18 hour reading gap.")
    grid_panel(result["grid_signal"])
    audit_panel(trial.ROOT, result["as_of_utc"])
    st.button("Refresh status")
    st.download_button("Download trial status",json.dumps(result,indent=2),
                       "trial-status.json",mime="application/json")
    return True
