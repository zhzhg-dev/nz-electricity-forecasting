"""Six-hour weather replay. Read the scored archive; do not fit or fetch in the app."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.interface import BAND, INK, OCHRE, SLATE, TEAL, plot


@st.cache_data(show_spinner=False, max_entries=2)
def _read(path: Path, modified: int):
    """The file modification time invalidates the cache after a replay."""
    frame = pd.read_csv(path, usecols=["model", "target_start_utc", "actual_mw", "p05",
                                       "p50", "p95", "risk", "init_utc"])
    local = pd.to_datetime(frame.target_start_utc, utc=True).dt.tz_convert("Pacific/Auckland")
    frame["day"] = local.dt.date
    frame["clock"] = local.dt.strftime("%H:%M %Z")
    return frame.sort_values("target_start_utc")


def _chart(day, model):
    wet = day[day.model == model]
    dry = day[day.model == "no_weather"]
    # Local timezone abbreviations keep the repeated autumn hour distinct.
    fig = go.Figure()
    for col, fill in (("p05", None), ("p95", "tonexty")):
        fig.add_scatter(x=wet.clock, y=wet[col], mode="lines", line_width=0,
                        fill=fill, fillcolor=BAND, showlegend=False, hoverinfo="skip")
    for series, label, color, dash in (
        (wet.actual_mw, "Actual", INK, "solid"),
        (dry.p50, "Without weather", SLATE, "dash"),
        (wet.p50, "With weather", TEAL, "solid"),
    ):
        fig.add_scatter(x=day.loc[series.index, "clock"], y=series, name=label, mode="lines",
                        line=dict(color=color, width=2, dash=dash),
                        hovertemplate="%{y:,.0f} MW<extra>%{fullData.name}</extra>")
    fig.add_hline(y=1836, line_color=OCHRE, line_width=1, line_dash="dot")
    ticks = wet.clock[wet.clock.str[:5].isin(["00:00", "04:00", "08:00", "12:00", "16:00", "20:00"])]
    fig.update_xaxes(type="category", tickvals=ticks, ticktext=ticks.str[:5])
    fig.update_layout(height=320, hovermode="x unified", yaxis_title="Demand (MW)",
                      margin=dict(l=0, r=8, b=0, t=64),
                      legend=dict(orientation="h", y=1.03, yanchor="bottom", x=0))
    return fig


def show(root: Path):
    st.title("Weather and peak demand", anchor=False)
    st.caption("Upper North Island, six hours ahead. Historical replay with 150 minutes of "
               "demand readings withheld. Weather release times are assumed, not observed.")
    path = root / "reports" / "v5_weather_predictions.csv.gz"
    summary = path.with_name("v5_weather.csv")
    if not path.is_file() or not summary.is_file():
        st.warning("Weather replay unavailable. Restore the scored archive and summary from reports.")
        return
    scores = pd.read_csv(summary)
    frame = _read(path, path.stat().st_mtime_ns)
    left, middle, right = st.columns(3)
    period = left.selectbox("Score window", scores.period.unique())
    if period.startswith("Winter"):
        frame = frame[frame.day.map(lambda d: 6 <= d.month <= 8)]
    peak_day = frame.loc[frame.actual_mw.idxmax(), "day"]
    days = {d.strftime("%d %b %Y") + (" · peak" if d == peak_day else ""): d
            for d in frame.day.unique()}
    label = middle.selectbox("Replay day (NZ)", list(days), index=list(days.values()).index(peak_day))
    date = days[label]
    lag = right.selectbox("Weather release delay", ["8 hours", "12 hours"])
    model = "weather" if lag == "8 hours" else "weather_slow"
    day = frame[frame.day == date]
    plot(_chart(day, model))
    chosen = day[day.model == model]
    peak = chosen.loc[chosen.actual_mw.idxmax()]
    run = pd.Timestamp(peak.init_utc).strftime("%d %b %H:%M UTC")
    st.caption(f"Shading: 90% weather interval. Dotted line: 1,836 MW. At the day’s highest "
               f"observed load ({peak.clock}), the model assigned a {peak.risk:.1%} chance of "
               f"reaching that threshold using the {run} weather run.")

    rows = scores[scores.period == period].set_index("model")
    wet, v4 = rows.loc[model], rows.loc["v4"]
    st.subheader(f"{period} · {int(wet.n):,} half-hours", anchor=False)
    st.write(f"Weather reduced mean absolute error by **{-wet.delta_vs_dry_mw:.2f} MW** against "
             f"the same model without temperature. Across {int(wet.high_n):,} high-load periods "
             f"it still underpredicted by **{-wet.high_bias_mw:.1f} MW** on average, compared "
             f"with {-v4.high_bias_mw:.1f} MW for V4.")
    table = rows.loc[["v4", "no_weather", model]]
    st.dataframe(pd.DataFrame({
        "Model": ["V4", "Without weather", f"Weather (+{lag})"],
        "MAE (MW)": table.mae_mw.round(2),
        "90% coverage": table.coverage_90.map("{:.1%}".format),
        "High coverage": table.high_coverage_90.map("{:.1%}".format),
        "False alerts": table.fp,
        "Misses": table.fn,
        "Brier score": table.brier.round(5),
    }), hide_index=True, use_container_width=True)
    st.caption("High coverage is measured only when actual demand reached 1,836 MW. Alerts count "
               "half-hours with forecast risk ≥20%. Lower Brier scores mean more accurate risk "
               "estimates. Archived ECMWF forecasts via Open-Meteo, not a live feed. "
               "[Methods and data](https://github.com/zhzhg-dev/nz-electricity-forecasting/"
               "blob/main/docs/v5_weather.md)")
