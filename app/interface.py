"""Shared layout and drawing conventions for the electricity workspace."""
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

INK = "#1C292E"
TEAL = "#007568"
MUTED = "#56686D"
SLATE = "#6D8290"
OCHRE = "#996137"
BAND = "rgba(22, 147, 127, 0.13)"
GRID = "#E8EDED"
FONT = '"Helvetica Neue", "Segoe UI", Helvetica, Arial, sans-serif'

AREAS = {"Outlook": "outlook", "Network": "network", "Weather": "weather",
         "Storage": "storage", "Service": "service", "Research": "research"}

# Older research URLs retain their original meanings.
SECTIONS = {
    "Forecast comparison": ("Demand", "demand"),
    "Field studies": ("Field studies", "studies"),
    "Price alerts": ("Price alerts", "prices"),
    "Regional model comparison": ("Regions", "regions"),
    "Demand forecast replay": ("Replay", "replay"),
    "Legacy models and price spikes": ("Archive", "archive"),
}

WORDMARK = """
<div class="brand">
  <span translate="no">NZ Electricity</span>
</div>
"""


def navigate():
    params = dict(st.query_params)
    params["view"] = SECTIONS[st.session_state.section][1]
    # A study is meaningful only within Field studies.
    if params["view"] != "studies":
        params.pop("study", None)
    st.query_params.from_dict(params)


def shell():
    st.html(Path(__file__).with_name("interface.css"))
    st.html('<a class="skip-link" href="#analysis">Skip to analysis</a>')
    views = list(SECTIONS)
    url_view = st.query_params.get("view", "")
    requested = next((k for k, (_, slug) in SECTIONS.items() if slug == url_view), None)
    if "area" not in st.session_state:
        st.session_state.area = next((k for k, slug in AREAS.items() if slug == url_view),
                                     "Research" if requested else "Outlook")

    def switch():
        st.query_params.from_dict({"view": AREAS[st.session_state.area]})

    with st.container(key="masthead"):
        brand, navigation = st.columns([1, 3], vertical_alignment="center")
        brand.html(WORDMARK)
        area = navigation.radio("Workspace", list(AREAS), key="area", horizontal=True,
                                label_visibility="collapsed", on_change=switch)
    st.html('<div id="analysis" tabindex="-1"></div>')
    if area != "Research":
        return area
    if "section" not in st.session_state:
        st.session_state.section = requested or views[0]
    with st.container(key="library"):
        return st.radio("Research library", views, key="section", horizontal=True,
                        label_visibility="collapsed", format_func=lambda v: SECTIONS[v][0],
                        on_change=navigate)


def polish(fig: go.Figure) -> go.Figure:
    """No ambient Plotly themes: axes, focus labels and legends use the page scale."""
    fig.update_layout(
        template="none", paper_bgcolor="white", plot_bgcolor="white", dragmode=False,
        colorway=[TEAL, SLATE, OCHRE, INK], font=dict(family=FONT, size=12, color=MUTED),
        hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(family=FONT, color="white", size=13)),
        legend=dict(font=dict(color=INK, size=12), bgcolor="rgba(0,0,0,0)", tracegroupgap=4),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True, fixedrange=True, title_standoff=12,
                     title_font_size=12, tickfont_size=11, ticks="outside", ticklen=6, tickcolor="white")
    fig.update_yaxes(zerolinecolor="#BDC9CA", gridcolor=GRID, showgrid=True, automargin=True, title_standoff=12,
                     fixedrange=True, title_font_size=12, tickfont_size=11, ticks="outside",
                     ticklen=6, tickcolor="white")
    return fig


def plot(fig, *, area=st):
    area.plotly_chart(polish(fig), use_container_width=True, theme=None,
                      config={"displayModeBar": False, "scrollZoom": False, "responsive": True})
